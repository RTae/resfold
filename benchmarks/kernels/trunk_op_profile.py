"""Stage and operation-level trunk bottleneck profiler for AF3 and Boltz-2.

Measures where trunk wall time goes on a single pass (``recycles=0``) without modifying ``src/``:
  1. Pass 1 (stage-boundary sync only): full unsynchronized trunk stage times
     (``embed_and_other_s``, ``msa_stack_s``, ``pairformer_stack_s``), PCIe volume, quant time,
     and exposed wait via ``src.runtime.offload_events``.
  2. Pass 2 (up to 3 blocks per stack): block 0 warmup, block 1 synchronized exclusive per-op
     decomposition across every ``src.stacks.host`` / ``pair_stream`` / ``msa`` operation, and
     block 2 (or last available on CUDA) CUPTI CUDA kernel category breakdown.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import functools  # noqa: E402
import gc  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.kernels.cute_profile_ab import (  # noqa: E402
    _extract_cupti_summary,
    _git_head,
    _query_gpu_telemetry,
)
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import resfold_fold as af3_resfold_fold  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops import msa as msa_ops  # noqa: E402
from src.ops import transition as transition_ops  # noqa: E402
from src.runtime import offload_events  # noqa: E402
from src.runtime import pair_stream as stream_ops  # noqa: E402
from src.runtime.host_grid import HostWhole  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.stacks import gpu, host  # noqa: E402

GIB = float(2**30)
SUPPORTED_MODELS = ("af3", "boltz2")
DEFAULT_ARMS = ("resfold_mxfp8_int4", "resfold_int4_int4")


class _StopAfterTrunk(Exception):
    """Sentinel raised cleanly once the trunk stage finishes (skipping diffusion/heads)."""


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class _ExclusiveOpTimer:
    """Nesting-aware synchronized timer tracking exclusive wall time and call counts per op label."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.enabled = False
        self.exclusive_s: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self._stack: list[list[Any]] = []  # [label, t_start, child_s]

    @contextlib.contextmanager
    def measure(self, label: str):
        if not self.enabled:
            yield
            return
        # Avoid splitting one logical op if an outer wrapper calls an inner wrapper with the same label.
        if self._stack and self._stack[-1][0] == label:
            yield
            return
        _sync(self.device)
        t0 = time.perf_counter()
        frame = [label, t0, 0.0]
        self._stack.append(frame)
        try:
            yield
        finally:
            _sync(self.device)
            dt = time.perf_counter() - frame[1]
            self._stack.pop()
            excl = max(0.0, dt - frame[2])
            self.exclusive_s[label] += excl
            self.calls[label] += 1
            if self._stack:
                self._stack[-1][2] += dt

    def reset(self) -> None:
        self.exclusive_s.clear()
        self.calls.clear()
        self._stack.clear()

    def snapshot(self) -> dict[str, dict[str, Any]]:
        total = sum(self.exclusive_s.values())
        out: dict[str, dict[str, Any]] = {}
        for label, secs in sorted(self.exclusive_s.items(), key=lambda kv: kv[1], reverse=True):
            out[label] = {
                "calls": int(self.calls[label]),
                "total_ms": round(secs * 1000.0, 4),
                "share_pct": round((100.0 * secs / total) if total > 0.0 else 0.0, 2),
            }
        return out


@contextlib.contextmanager
def _patched_attrs(patches: list[tuple[Any, str, Any]]):
    """Temporarily replace attributes on objects/modules and restore them cleanly."""
    saved = [(obj, attr, getattr(obj, attr)) for obj, attr, _ in patches]
    for obj, attr, val in patches:
        setattr(obj, attr, val)
    try:
        yield
    finally:
        for obj, attr, orig in reversed(saved):
            setattr(obj, attr, orig)


def _make_args_ns(
    *,
    model: str,
    backend: str,
    band_rows: int,
    trimul_band: int,
    seed: int,
    weights: Path | None,
) -> argparse.Namespace:
    return argparse.Namespace(
        model=model,
        backend=backend,
        band_rows=int(band_rows),
        trimul_band=int(trimul_band),
        seed=int(seed),
        weights=weights,
        r_cut=12.0,
        sigma_cut=16.0,
        res_keep_frac=None,
        tier_int4_frac=0.15,
        tier_u2_3d_frac=0.15,
    )


def _check_imports() -> dict[str, Any]:
    symbols = {}
    for mod_name, attr in (
        ("benchmarks.run.resfold_benchmark", "_make_resfold_cfg"),
        ("benchmarks.run.resfold_e2e", "ARM_SPECS"),
        ("benchmarks.run.resfold_e2e", "_load_model_params"),
        ("benchmarks.kernels.cute_profile_ab", "_extract_cupti_summary"),
        ("src.stacks.host", "pairformer_stack"),
        ("src.stacks.host", "msa_stack"),
        ("src.models.af3.model", "resfold_fold"),
        ("src.models.boltz2.model", "resfold_fold"),
    ):
        mod = importlib.import_module(mod_name)
        symbols[f"{mod_name}:{attr}"] = hasattr(mod, attr)
    return {
        "stage": "check",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "symbols_ok": symbols,
        "passed": all(symbols.values()),
    }


def _invoke_trunk_only(
    model_name: str,
    params: Any,
    config: Any,
    batch: dict[str, torch.Tensor],
    cfg: Any,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    """Run ``resfold_fold`` through trunk completion and abort cleanly before diffusion."""
    timings: dict[str, float] = {}
    t_dist0 = [0.0]

    def on_phase(name: str) -> None:
        if name == "trunk":
            _sync(device)
            raise _StopAfterTrunk

    if model_name == "af3":
        orig_run_trunk = AF3Model.run_trunk

        @functools.wraps(orig_run_trunk)
        def wrapped_run_trunk(self, *args, **kwargs):
            emb = orig_run_trunk(self, *args, **kwargs)
            _sync(device)
            timings["trunk_done_s"] = time.perf_counter()
            close_pair(emb)
            raise _StopAfterTrunk

        with _patched_attrs([(AF3Model, "run_trunk", wrapped_run_trunk)]):
            t0 = time.perf_counter()
            with contextlib.suppress(_StopAfterTrunk):
                af3_resfold_fold(
                    params,
                    batch,
                    cfg,
                    config=config,
                    num_recycles=0,
                    num_samples=1,
                    steps=1,
                    generator=torch.Generator(device="cpu").manual_seed(seed),
                    on_phase=on_phase,
                )
            end = timings.get("trunk_done_s", time.perf_counter())
            timings["wall_s"] = max(0.0, end - t0)
        return timings

    orig_distogram = boltz2_model._distogram

    def wrapped_distogram(*args, **kwargs):
        _sync(device)
        t_dist0[0] = time.perf_counter()
        out = orig_distogram(*args, **kwargs)
        _sync(device)
        timings["distogram_s"] = time.perf_counter() - t_dist0[0]
        return out

    with _patched_attrs([(boltz2_model, "_distogram", wrapped_distogram)]):
        _sync(device)
        t0 = time.perf_counter()
        with contextlib.suppress(_StopAfterTrunk):
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(seed + 1))
            boltz2_model.resfold_fold(
                params,
                batch,
                cfg,
                config=config,
                recycling_steps=0,
                sampling_steps=1,
                samples=1,
                msa_indices=None,
                draws=draws,
                phase_hook=on_phase,
            )
        _sync(device)
        total_s = time.perf_counter() - t0
        timings["wall_s"] = max(0.0, total_s - timings.get("distogram_s", 0.0))
    return timings


def _run_pass1_stages(
    model_name: str,
    params: Any,
    config: Any,
    batch: dict[str, torch.Tensor],
    cfg: Any,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Pass 1: full single trunk pass with stage-boundary syncs only and communication tracking."""
    stage_t: dict[str, float] = {"msa_stack_s": 0.0, "pairformer_stack_s": 0.0}
    stack_meta: dict[str, Any] = {}

    orig_msa_stack = host.msa_stack
    orig_pf_stack = host.pairformer_stack

    def wrapped_msa_stack(blocks, msa, stream, msa_mask, pair_mask, **kwargs):
        stack_meta["msa_blocks"] = len(blocks)
        if torch.is_tensor(msa):
            stack_meta["msa_shape"] = list(msa.shape)
        elif isinstance(msa, list) and msa and torch.is_tensor(msa[0]):
            stack_meta["msa_shape"] = list(msa[0].shape)
        _sync(device)
        t0 = time.perf_counter()
        out = orig_msa_stack(blocks, msa, stream, msa_mask, pair_mask, **kwargs)
        _sync(device)
        stage_t["msa_stack_s"] += time.perf_counter() - t0
        return out

    def wrapped_pf_stack(blocks, stream, single, pair_mask, seq_mask, **kwargs):
        stack_meta["pairformer_blocks"] = len(blocks)
        _sync(device)
        t0 = time.perf_counter()
        out = orig_pf_stack(blocks, stream, single, pair_mask, seq_mask, **kwargs)
        _sync(device)
        stage_t["pairformer_stack_s"] += time.perf_counter() - t0
        return out

    if device.type == "cuda":
        _sync(device)
        torch.cuda.reset_peak_memory_stats(device)

    recorder = offload_events.Recorder() if device.type == "cuda" else None
    prev_rec = offload_events.set_recorder(recorder) if recorder is not None else None
    try:
        if recorder is not None:
            recorder.phase("trunk")
        with _patched_attrs(
            [
                (host, "msa_stack", wrapped_msa_stack),
                (host, "pairformer_stack", wrapped_pf_stack),
            ]
        ):
            timings = _invoke_trunk_only(
                model_name, params, config, batch, cfg, seed=seed, device=device
            )
    finally:
        if recorder is not None:
            offload_events.set_recorder(prev_rec)

    wall_s = float(timings["wall_s"])
    other_s = max(0.0, wall_s - stage_t["msa_stack_s"] - stage_t["pairformer_stack_s"])
    comm = bench_driver.summarize_communication(recorder, {"trunk": "trunk"}, wall_s, {})

    alloc_gib = round(torch.cuda.max_memory_allocated(device) / GIB, 4) if device.type == "cuda" else None
    res_gib = round(torch.cuda.max_memory_reserved(device) / GIB, 4) if device.type == "cuda" else None

    def _pct(x: float) -> float:
        return round(100.0 * x / wall_s, 2) if wall_s > 0.0 else 0.0

    return {
        "wall_s": round(wall_s, 4),
        "stages": {
            "embed_and_other_s": round(other_s, 4),
            "embed_and_other_pct": _pct(other_s),
            "msa_stack_s": round(stage_t["msa_stack_s"], 4),
            "msa_stack_pct": _pct(stage_t["msa_stack_s"]),
            "pairformer_stack_s": round(stage_t["pairformer_stack_s"], 4),
            "pairformer_stack_pct": _pct(stage_t["pairformer_stack_s"]),
            "distogram_s": round(timings.get("distogram_s", 0.0), 4),
        },
        "stack_meta": stack_meta,
        "peak_allocated_gib": alloc_gib,
        "peak_reserved_gib": res_gib,
        "comm": {
            "h2d_gib": comm.get("h2d_gib"),
            "d2h_gib": comm.get("d2h_gib"),
            "total_gib": comm.get("total_gib"),
            "quant_s": comm.get("quant_s"),
            "quant_pct": comm.get("quant_pct_of_wall"),
            "exposed_wait_s": comm.get("exposed_wait_s"),
            "wait_pct": comm.get("wait_pct_of_wall"),
            "overlap_pct": comm.get("overlap_pct"),
            "h2d_gib_per_s": comm.get("h2d_gib_per_s"),
        },
    }


def _run_pass2_ops(
    model_name: str,
    params: Any,
    config: Any,
    batch: dict[str, torch.Tensor],
    cfg: Any,
    *,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Pass 2: slice to up to 3 blocks/stack; measure exclusive op breakdown & CUPTI trace."""
    timer = _ExclusiveOpTimer(device)
    active_stack = ["pairformer"]
    msa_timed: dict[str, Any] = {}
    pf_timed: dict[str, Any] = {}
    cupti_traces: dict[str, Any] = {}

    orig_msa_stack = host.msa_stack
    orig_pf_stack = host.pairformer_stack
    orig_msa_iter = host._msa_iteration
    orig_pf_iter = host._pairformer_iteration
    orig_pf_iter_chained = host._pairformer_iteration_chained
    orig_trimul = host.triangle_multiplication
    orig_triattn = host.triangle_attention
    orig_pair_trans = host.pair_transition
    orig_trans_op = transition_ops.transition
    orig_gpu_trans = gpu.transition
    orig_gpu_single = gpu.single_attention
    orig_opm = stream_ops.outer_product_mean
    orig_stream_msa_attn = stream_ops.msa_attention
    orig_ops_msa_attn = msa_ops.msa_attention
    orig_stream_logits = stream_ops.pair_logits
    orig_stream_pba = stream_ops.pair_bias_attention
    orig_bias_add = stream_ops.TriangleBias.add
    orig_bias_finish = stream_ops.TriangleBias.finish
    orig_op_add = stream_ops.TriangleOperand.add
    orig_op_finish = stream_ops.TriangleOperand.finish
    orig_logits_add = stream_ops.PairLogits.add
    orig_logits_finish = stream_ops.PairLogits.finish
    orig_host_store = HostWhole.store
    orig_host_load = HostWhole.load

    def _run_one_iter(stack_name: str, block_idx: int, timed_idx: int, cupti_idx: int | None, fn, *args, **kwargs):
        if block_idx == timed_idx:
            timer.reset()
            timer.enabled = True
            _sync(device)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kwargs)
            finally:
                _sync(device)
                wall_ms = (time.perf_counter() - t0) * 1000.0
                timer.enabled = False
                snap = timer.snapshot()
                payload = {
                    "block_index": block_idx,
                    "block_wall_ms": round(wall_ms, 4),
                    "ops": snap,
                }
                if stack_name == "msa":
                    msa_timed.update(payload)
                else:
                    pf_timed.update(payload)
        if cupti_idx is not None and block_idx == cupti_idx and device.type == "cuda":
            _sync(device)
            t0 = time.perf_counter()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
                with_stack=False,
            ) as prof:
                out = fn(*args, **kwargs)
            _sync(device)
            wall_ms = (time.perf_counter() - t0) * 1000.0
            try:
                cupti_traces[stack_name] = _extract_cupti_summary(
                    prof, iters=1, wall_ms_per_call=wall_ms, cpu_dispatch_us_per_call=0.0, top_n=12
                )
            except Exception as exc:
                cupti_traces[stack_name] = {"error": f"{type(exc).__name__}: {exc}"}
            return out
        return fn(*args, **kwargs)

    msa_call_idx = [0]
    msa_timed_idx = [0]
    msa_cupti_idx: list[int | None] = [None]

    def wrapped_msa_stack(blocks, msa, stream, msa_mask, pair_mask, **kwargs):
        n_orig = len(blocks)
        keep = min(3, n_orig)
        msa_call_idx[0] = 0
        msa_timed_idx[0] = 1 if keep >= 2 else 0
        msa_cupti_idx[0] = (2 if keep >= 3 else (1 if keep == 2 else 0)) if device.type == "cuda" else None
        active_stack[0] = "msa"
        msa_timed["total_blocks_in_trunk"] = n_orig
        try:
            return orig_msa_stack(blocks[:keep], msa, stream, msa_mask, pair_mask, **kwargs)
        finally:
            active_stack[0] = "pairformer"

    def wrapped_msa_iter(*args, **kwargs):
        idx = msa_call_idx[0]
        msa_call_idx[0] += 1
        return _run_one_iter("msa", idx, msa_timed_idx[0], msa_cupti_idx[0], orig_msa_iter, *args, **kwargs)

    pf_call_idx = [0]
    pf_timed_idx = [0]
    pf_cupti_idx: list[int | None] = [None]

    def wrapped_pf_stack(blocks, stream, single, pair_mask, seq_mask, **kwargs):
        n_orig = len(blocks)
        keep = min(3, n_orig)
        pf_call_idx[0] = 0
        pf_timed_idx[0] = 1 if keep >= 2 else 0
        pf_cupti_idx[0] = (2 if keep >= 3 else (1 if keep == 2 else 0)) if device.type == "cuda" else None
        active_stack[0] = "pairformer"
        pf_timed["total_blocks_in_trunk"] = n_orig
        return orig_pf_stack(blocks[:keep], stream, single, pair_mask, seq_mask, **kwargs)

    def wrapped_pf_iter(*args, **kwargs):
        idx = pf_call_idx[0]
        pf_call_idx[0] += 1
        return _run_one_iter("pairformer", idx, pf_timed_idx[0], pf_cupti_idx[0], orig_pf_iter, *args, **kwargs)

    def wrapped_pf_iter_chained(*args, **kwargs):
        idx = pf_call_idx[0]
        pf_call_idx[0] += 1
        return _run_one_iter("pairformer", idx, pf_timed_idx[0], pf_cupti_idx[0], orig_pf_iter_chained, *args, **kwargs)

    def wrapped_trimul(*args, outgoing: bool, **kwargs):
        label = "tri_mul_out" if outgoing else "tri_mul_in"
        with timer.measure(label):
            return orig_trimul(*args, outgoing=outgoing, **kwargs)

    def wrapped_triattn(*args, transpose: bool, **kwargs):
        label = "tri_attn_end" if transpose else "tri_attn_start"
        with timer.measure(label):
            return orig_triattn(*args, transpose=transpose, **kwargs)

    def wrapped_pair_trans(*args, **kwargs):
        with timer.measure("pair_transition"):
            return orig_pair_trans(*args, **kwargs)

    def wrapped_gpu_trans(*args, **kwargs):
        label = "msa_transition" if active_stack[0] == "msa" else "single_transition"
        with timer.measure(label):
            return orig_gpu_trans(*args, **kwargs)

    def wrapped_trans_op(*args, **kwargs):
        # Outer wrappers handle msa_transition, single_transition, and unchained pair_transition.
        if timer._stack and timer._stack[-1][0] in ("msa_transition", "single_transition", "pair_transition"):
            return orig_trans_op(*args, **kwargs)
        with timer.measure("pair_transition"):
            return orig_trans_op(*args, **kwargs)

    def wrapped_gpu_single(*args, **kwargs):
        with timer.measure("single_attn"):
            return orig_gpu_single(*args, **kwargs)

    def wrapped_stream_pba(*args, **kwargs):
        with timer.measure("single_attn"):
            return orig_stream_pba(*args, **kwargs)

    def wrapped_opm(*args, **kwargs):
        with timer.measure("msa_opm"):
            return orig_opm(*args, **kwargs)

    def wrapped_stream_msa_attn(*args, **kwargs):
        with timer.measure("msa_attn"):
            return orig_stream_msa_attn(*args, **kwargs)

    def wrapped_ops_msa_attn(*args, **kwargs):
        with timer.measure("msa_attn"):
            return orig_ops_msa_attn(*args, **kwargs)

    def wrapped_stream_logits(*args, **kwargs):
        with timer.measure("single_logits"):
            return orig_stream_logits(*args, **kwargs)

    def wrapped_bias_add(self, *args, **kwargs):
        with timer.measure("tri_bias_build"):
            return orig_bias_add(self, *args, **kwargs)

    def wrapped_bias_finish(self, *args, **kwargs):
        with timer.measure("tri_bias_build"):
            return orig_bias_finish(self, *args, **kwargs)

    def wrapped_op_add(self, *args, **kwargs):
        with timer.measure("trimul_operand_build"):
            return orig_op_add(self, *args, **kwargs)

    def wrapped_op_finish(self, *args, **kwargs):
        with timer.measure("trimul_operand_build"):
            return orig_op_finish(self, *args, **kwargs)

    def wrapped_logits_add(self, *args, **kwargs):
        with timer.measure("single_logits"):
            return orig_logits_add(self, *args, **kwargs)

    def wrapped_logits_finish(self, *args, **kwargs):
        with timer.measure("single_logits"):
            return orig_logits_finish(self, *args, **kwargs)

    def wrapped_host_store(self, *args, **kwargs):
        with timer.measure("msa_host_store_load"):
            return orig_host_store(self, *args, **kwargs)

    def wrapped_host_load(self, *args, **kwargs):
        with timer.measure("msa_host_store_load"):
            return orig_host_load(self, *args, **kwargs)

    patches = [
        (host, "msa_stack", wrapped_msa_stack),
        (host, "pairformer_stack", wrapped_pf_stack),
        (host, "_msa_iteration", wrapped_msa_iter),
        (host, "_pairformer_iteration", wrapped_pf_iter),
        (host, "_pairformer_iteration_chained", wrapped_pf_iter_chained),
        (host, "triangle_multiplication", wrapped_trimul),
        (host, "triangle_attention", wrapped_triattn),
        (host, "pair_transition", wrapped_pair_trans),
        (gpu, "transition", wrapped_gpu_trans),
        (transition_ops, "transition", wrapped_trans_op),
        (gpu, "single_attention", wrapped_gpu_single),
        (stream_ops, "pair_bias_attention", wrapped_stream_pba),
        (stream_ops, "outer_product_mean", wrapped_opm),
        (stream_ops, "msa_attention", wrapped_stream_msa_attn),
        (msa_ops, "msa_attention", wrapped_ops_msa_attn),
        (stream_ops, "pair_logits", wrapped_stream_logits),
        (stream_ops.TriangleBias, "add", wrapped_bias_add),
        (stream_ops.TriangleBias, "finish", wrapped_bias_finish),
        (stream_ops.TriangleOperand, "add", wrapped_op_add),
        (stream_ops.TriangleOperand, "finish", wrapped_op_finish),
        (stream_ops.PairLogits, "add", wrapped_logits_add),
        (stream_ops.PairLogits, "finish", wrapped_logits_finish),
        (HostWhole, "store", wrapped_host_store),
        (HostWhole, "load", wrapped_host_load),
    ]

    with _patched_attrs(patches):
        _invoke_trunk_only(model_name, params, config, batch, cfg, seed=seed, device=device)

    return {
        "msa_block": msa_timed,
        "pairformer_block": pf_timed,
        "cupti": cupti_traces,
    }


def _project_full_pass(pass2: dict[str, Any]) -> dict[str, Any]:
    """Project full-pass operation seconds from Pass 2 single-block measurements."""
    by_op_s: dict[str, float] = defaultdict(float)
    for section_key in ("msa_block", "pairformer_block"):
        sec = pass2.get(section_key) or {}
        n_blocks = int(sec.get("total_blocks_in_trunk", 0))
        for op, vals in (sec.get("ops") or {}).items():
            by_op_s[op] += n_blocks * (float(vals["total_ms"]) / 1000.0)
    total_proj = sum(by_op_s.values())
    return {
        "projected_ops_total_s": round(total_proj, 4),
        "ops": {
            op: {
                "projected_s": round(secs, 4),
                "share_pct": round((100.0 * secs / total_proj) if total_proj > 0.0 else 0.0, 2),
            }
            for op, secs in sorted(by_op_s.items(), key=lambda kv: kv[1], reverse=True)
        },
    }


def run_profile_stage(
    *,
    models: list[str],
    arms: list[str],
    case_dir: Path | None,
    synthetic: bool,
    tokens: int,
    backend: str,
    device_str: str,
    band_rows: int,
    trimul_band: int,
    seed: int,
    weights: Path | None,
) -> dict[str, Any]:
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")
    if case_dir is None and not synthetic:
        raise ValueError("Pass either --case-dir PATH or --synthetic")
    if len(models) > 1 and weights is not None:
        raise ValueError("--weights applies to one model; use env vars for multiple models")

    tele_before = _query_gpu_telemetry() if device.type == "cuda" else {}
    entries: list[dict[str, Any]] = []

    for model_name in models:
        args_ns = _make_args_ns(
            model=model_name,
            backend=backend,
            band_rows=band_rows,
            trimul_band=trimul_band,
            seed=seed,
            weights=weights,
        )
        wpath = (
            None
            if (synthetic and weights is None)
            else e2e_driver._resolve_weights_path(model_name, weights, synthetic=synthetic)
        )
        if not synthetic and wpath is None:
            raise FileNotFoundError(f"Missing checkpoint env var for {model_name}")
        params, config = e2e_driver._load_model_params(args_ns, device, wpath)
        if synthetic:
            if model_name == "af3":
                batch = e2e_driver._synthetic_af3_batch(tokens, seed=seed)
            else:
                batch = e2e_driver._synthetic_boltz2_batch(tokens, seed=seed)
            batch = e2e_driver._place_batch(model_name, batch, device)
            n_actual = tokens
            case_label = f"synthetic_n{tokens}"
        else:
            assert case_dir is not None
            case_spec = bench_driver.discover_cases(
                prepared_dir=case_dir.parent,
                cases_filter=(case_dir.name,),
            )[0]
            bpath = case_spec.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                raise FileNotFoundError(f"Missing {model_name} batch under {case_dir}: {bpath}")
            batch, n_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
            case_label = case_spec.name

        for arm_name in arms:
            arm_spec = e2e_driver.ARM_SPECS[arm_name]
            if arm_spec.residual_pair_format is None:
                raise ValueError(f"trunk_op_profile requires a ResFold arm with residual_pair_format, got {arm_name!r}")
            cfg = bench_driver._make_resfold_cfg(args_ns, arm_spec)
            plan = cfg.resolve_plan(n_actual, device, channels=128)
            pass1 = _run_pass1_stages(model_name, params, config, batch, cfg, seed=seed, device=device)
            pass2 = _run_pass2_ops(model_name, params, config, batch, cfg, seed=seed, device=device)
            entries.append(
                {
                    "model": model_name,
                    "arm": arm_name,
                    "case": case_label,
                    "tokens": int(n_actual),
                    "backend": backend,
                    "band_rows": int(band_rows),
                    "trimul_band": int(trimul_band),
                    "trimul_tiles": bool(plan.trimul_tiles),
                    "pass1_full_single_pass": pass1,
                    "pass2_op_decomposition": pass2,
                    "projected_full_pass": _project_full_pass(pass2),
                }
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del params, config, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tele_after = _query_gpu_telemetry() if device.type == "cuda" else {}
    return {
        "schema_version": 1,
        "stage": "profile",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "capability": list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else [],
        "torch": torch.__version__,
        "telemetry_before": tele_before,
        "telemetry_after": tele_after,
        "entries": entries,
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Profile AF3 and Boltz-2 trunk stage and operation breakdown")
    p.add_argument("--stage", choices=("check", "profile"), default="check")
    p.add_argument("--models", default=",".join(SUPPORTED_MODELS))
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--case-dir", type=Path, default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--tokens", type=int, default=64)
    p.add_argument("--backend", default="cute", choices=("torch", "triton", "cute"))
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--out", type=Path, default=None)
    return p


def _parse_csv(val: str, valid: tuple[str, ...], flag: str) -> list[str]:
    items = [x.strip() for x in val.split(",") if x.strip()]
    if not items:
        raise ValueError(f"{flag} requires at least one entry")
    bad = [x for x in items if x not in valid]
    if bad:
        raise ValueError(f"unsupported {flag} value(s) {bad}; expected subset of {valid}")
    return items


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "check":
        rep = _check_imports()
    else:
        models = _parse_csv(args.models, SUPPORTED_MODELS, "--models")
        arms = _parse_csv(args.arms, tuple(e2e_driver.ARM_SPECS), "--arms")
        rep = run_profile_stage(
            models=models,
            arms=arms,
            case_dir=args.case_dir,
            synthetic=args.synthetic,
            tokens=args.tokens,
            backend=args.backend,
            device_str=args.device,
            band_rows=args.band_rows,
            trimul_band=args.trimul_band,
            seed=args.seed,
            weights=args.weights,
        )

    text = json.dumps(rep, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if rep.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
