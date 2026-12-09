"""Gate 66b: Warp-local R_32 4b+4b (144 B/pair) Q3 stack replay and Level-3 E2E verification.

Evaluates ``r32_int4_i4lo`` (72 B GPU + 72 B host = 144 B/pair, a 1.89x host/PCIe reduction vs
shipping ``int4_i8lo_full`` at 136 B host) without editing ``src/``:
  - Stage ``q3``: Head-to-head full-stack ``Pairformer`` error-feedback replay across 6 schedules
    (``int4_i8lo_full``, ``mxfp8_i4lo_full``, ``mxfp8_i4lo_ro_bypass``, ``r32_int4_i4lo``,
    ``r128_int4_i4lo``, ``raw_int4_i4lo``) on ``af3`` (48 blocks) and ``boltz2`` (64 blocks).
  - Stage ``fold``: Isolated subprocess Level-3 real multi-recycle E2E folds (``10`` AF3 / ``3``
    Boltz-2 recycles, ``200`` diffusion steps, ``5`` samples) across ``control_bf16``,
    ``int4_i8lo_full``, ``r32_int4_i4lo``, and ``raw_int4_i4lo`` by patching
    ``src.stacks.gpu.pairformer_stack`` for main trunk stacks (``len(blocks) >= 20``).
  - Stage ``score``: Scores heavy-atom mmCIF outputs with ``USalign`` TM-score, BioIR CA lDDT, and
    CCP4 monomer geometry via ``resfold_benchmark._score_and_aggregate``, then writes the Gate 66b
    ``GO`` / ``NO-GO`` verdict.

This probe emulates ``4b+4b`` and ``4b+8b`` trunk quantization numerically on a resident BF16 pair
grid to prove Level-2 (Q3) and Level-3 (structure and covalent geometry) accuracy only. It makes
no Level-4 GPU VRAM or wall-time claims.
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
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    SUPPORTED_MODELS,
    _patched_attrs,
    _query_gpu_stats,
    _sampled_blocks,
    _StopAfterPairformer,
)
from benchmarks.accuracy.gate62_low_rank_bias_probe import _boltz2_probe_offload  # noqa: E402
from benchmarks.accuracy.gate66_channel_rotation_z_probe import (  # noqa: E402
    DEFAULT_CHUNK_ROWS,
    RESIDUAL_PAIR_BYTE_BUDGETS,
    _get_rot_cache,
    _replay_pairformer_block,
    _slice_pair,
    quantize_pair_arm_chunked,
    replay_pairformer_stack_error_feedback,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

GIB = float(2**30)
DEFAULT_PREPARED_DIR = bench_driver.DEFAULT_PREPARED_DIR
DEFAULT_USALIGN = bench_driver.DEFAULT_USALIGN
MAIN_TRUNK_MIN_BLOCKS = 20

# Head-to-head Q3 schedules: (arm_full, arm_hi, read_only_hi_bypass).
Q3_66B_SCHEDULES: dict[str, tuple[str, str, bool]] = {
    "int4_i8lo_full": ("int4_i8lo_full", "raw_int4_g32_0lo", False),
    "mxfp8_i4lo_full": ("mxfp8_i4lo_full", "mxfp8_0lo", False),
    "mxfp8_i4lo_ro_bypass": ("mxfp8_i4lo_full", "mxfp8_0lo", True),
    "r32_int4_i4lo": ("r32_int4_i4lo", "r32_int4_g32_0lo", False),
    "r128_int4_i4lo": ("r128_int4_i4lo", "r128_int4_g32_0lo", False),
    "raw_int4_i4lo": ("raw_int4_i4lo", "raw_int4_g32_0lo", False),
}

# Level-3 E2E arms and their C=128 pair byte budgets (GPU, host, total).
L3_66B_ARMS: dict[str, tuple[int, int, int]] = {
    "control_bf16": (256, 0, 256),
    "int4_i8lo_full": RESIDUAL_PAIR_BYTE_BUDGETS["int4_i8lo_full"],
    "r32_int4_i4lo": RESIDUAL_PAIR_BYTE_BUDGETS["r32_int4_i4lo"],
    "raw_int4_i4lo": RESIDUAL_PAIR_BYTE_BUDGETS["raw_int4_i4lo"],
}
DEFAULT_L3_ARMS = ("control_bf16", "int4_i8lo_full", "r32_int4_i4lo", "raw_int4_i4lo")


@contextlib.contextmanager
def patch_pairformer_z_quantization(
    arm_name: str,
    counts: dict[str, int],
    *,
    seed: int = 0,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Patch ``src.stacks.gpu.pairformer_stack`` to apply per-sublayer trunk ``Z`` quantization."""
    if arm_name not in L3_66B_ARMS:
        raise ValueError(f"unknown arm {arm_name!r}; expected one of {tuple(L3_66B_ARMS)}")
    if arm_name == "control_bf16":
        yield
        return

    orig_pf_stack = trunk_gpu.pairformer_stack
    rot_caches: dict[torch.device, dict[tuple[str, int], torch.Tensor]] = {}

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks,
        pair,
        single,
        pair_mask,
        seq_mask,
        *,
        policy,
        conventions,
        inplace: bool = False,
        extra_logit_bias=None,
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )

        dev = pair.device
        rot_cache = rot_caches.get(dev)
        if rot_cache is None:
            rot_cache = _get_rot_cache(dev, seed=seed)
            rot_caches[dev] = rot_cache

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        q_init = quantize_pair_arm_chunked(
            act, arm_name, rot_cache=rot_cache, seed=seed, chunk_rows=chunk_rows, out_dtype=act.dtype
        )
        act.copy_(q_init)
        del q_init
        s_act = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
            if single is not None
            else None
        )
        for blk in blocks:
            act, s_act = _replay_pairformer_block(
                blk,
                act,
                pair_mask,
                s_act,
                seq_mask,
                policy=policy,
                conventions=conventions,
                extra_logit_bias=extra_logit_bias,
                arm_full=arm_name,
                arm_hi=arm_name,
                ro_bypass=False,
                rot_cache=rot_cache,
                seed=seed,
                chunk_rows=chunk_rows,
            )
            counts["pf_blocks"] = counts.get("pf_blocks", 0) + 1
        counts["pf_calls"] = counts.get("pf_calls", 0) + 1
        return act, s_act

    trunk_gpu.pairformer_stack = wrapped_pf_stack
    try:
        yield
    finally:
        trunk_gpu.pairformer_stack = orig_pf_stack


def run_q3_probe(
    model_name: str,
    *,
    case_dir: Path,
    backend: str,
    device: torch.device,
    weights_path: Path | None,
    seed: int = 1,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> dict[str, Any]:
    """Capture Pairformer trunk input on ``case_dir`` and replay ``Q3_66B_SCHEDULES``."""
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"model must be one of {SUPPORTED_MODELS}, got {model_name!r}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    args_ns = argparse.Namespace(
        model=model_name,
        release="preview2",
        seed=seed,
        weights=weights_path,
        band_rows=64,
        trimul_band=256,
        backend=backend,
    )
    wpath = weights_path if weights_path is not None else e2e_driver._resolve_weights_path(model_name, None)
    if wpath is None:
        raise FileNotFoundError(f"missing weights env var for {model_name}")
    params, config = e2e_driver._load_model_params(args_ns, device, wpath)

    case_spec = bench_driver.discover_cases(prepared_dir=case_dir.parent, cases_filter=(case_dir.name,))[0]
    bpath = case_spec.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"missing {model_name} batch in {case_dir}: {bpath}")
    batch, n_tokens, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)

    orig_pf_stack = trunk_gpu.pairformer_stack
    q3_state: dict[str, Any] = {}

    @torch.no_grad()
    def capture_pf_stack(
        blocks,
        pair,
        single,
        pair_mask,
        seq_mask,
        *,
        policy,
        conventions,
        inplace: bool = False,
        extra_logit_bias=None,
    ):
        if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )
        n = int(pair.shape[0])
        sampled = _sampled_blocks(len(blocks))
        valid_tok = (
            (seq_mask.reshape(-1) > 0.5)
            if (seq_mask is not None and seq_mask.numel() == n)
            else (pair_mask.diagonal() > 0.5)
        )
        valid_idx = valid_tok.nonzero(as_tuple=False).squeeze(-1)

        q3_state["blocks"] = blocks
        q3_state["pair_in"] = pair.detach().cpu()
        q3_state["single_in"] = single.detach().cpu() if single is not None else None
        q3_state["pair_mask"] = pair_mask
        q3_state["seq_mask"] = seq_mask
        q3_state["policy"] = policy
        q3_state["conventions"] = conventions
        q3_state["extra_logit_bias"] = extra_logit_bias
        q3_state["ref_ckpts"] = {}

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
            if single is not None
            else None
        )
        for b_idx, blk in enumerate(blocks):
            act, s_act = trunk_gpu._pairformer_iteration(
                blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
            )
            if b_idx in sampled:
                q3_state["ref_ckpts"][b_idx] = _slice_pair(act, valid_idx, 256)
        q3_state["ref_pair"] = act.detach().cpu()
        q3_state["ref_single"] = s_act.detach().cpu() if s_act is not None else None
        del act, s_act
        raise _StopAfterPairformer()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", capture_pf_stack)]), contextlib.suppress(
        _StopAfterPairformer
    ):
        policy = FastPolicy(backend=backend, band_rows=64, trimul_band_rows=256)
        if model_name == "af3":
            model = AF3Model(
                params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
            )
            gathers = model.atom_gathers(batch)
            model.run_trunk(batch, num_recycles=0, generator=torch.Generator("cpu").manual_seed(seed), gathers=gathers)
        else:
            b2_prec = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=64, trimul_band_rows=256)
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator("cpu").manual_seed(seed + 1))
            boltz2_model.fold(
                params,
                batch,
                recycling_steps=0,
                sampling_steps=2,
                samples=1,
                msa_indices=None,
                draws=draws,
                mode="recompute",
                precision=b2_prec,
                config=config,
                offload=_boltz2_probe_offload(),
            )

    if not q3_state:
        raise RuntimeError(f"failed to capture main Pairformer stack for {model_name}")

    q3_replay = replay_pairformer_stack_error_feedback(
        q3_state["blocks"],
        q3_state["pair_in"],
        q3_state["single_in"],
        q3_state["pair_mask"],
        q3_state["seq_mask"],
        policy=q3_state["policy"],
        conventions=q3_state["conventions"],
        schedules=Q3_66B_SCHEDULES,
        extra_logit_bias=q3_state["extra_logit_bias"],
        chunk_rows=chunk_rows,
        seed=0,
        ref_pair_cpu=q3_state["ref_pair"],
        ref_single_cpu=q3_state["ref_single"],
        ref_ckpts=q3_state["ref_ckpts"],
    )

    q3_state.clear()
    del params, config, batch
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "case": case_spec.name,
        "tokens": int(n_tokens),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **_query_gpu_stats(device),
        "q3_replay": q3_replay,
    }


def _execute_cell_forward(
    model_name: str,
    params,
    config,
    batch: dict[str, torch.Tensor],
    arm_name: str,
    args,
    device: torch.device,
) -> tuple[dict[str, Any], e2e_driver._PhaseTracker, float, dict[str, int]]:
    tracker = e2e_driver._PhaseTracker(device)
    counts: dict[str, int] = {"pf_calls": 0, "pf_blocks": 0, "pf_bypassed_small": 0}
    t0 = time.perf_counter()
    tracker.start_run()

    with patch_pairformer_z_quantization(arm_name, counts, seed=0, chunk_rows=int(args.chunk_rows)):
        if model_name == "af3":
            policy = FastPolicy(
                backend=args.backend,
                dtype=torch.bfloat16,
                band_rows=args.band_rows,
                trimul_band_rows=args.trimul_band,
            )
            model = AF3Model(
                params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
            )
            gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            gathers = model.atom_gathers(batch)
            embeddings = model.run_trunk(batch, num_recycles=args.recycles, generator=gen, gathers=gathers)
            tracker.mark("trunk")
            sampling: dict[str, Any] = {
                "num_steps": args.steps,
                "num_samples": args.samples,
                "attention_backend": args.backend,
                "token_bias_projection": "triton",
                "band_rows": args.band_rows,
                "offload_whole": True,
                "cache_dtype": torch.bfloat16,
                "generator": gen,
            }
            if gathers is not None:
                sampling["gathers"] = gathers
            try:
                diff_out = model.sample_diffusion(batch, embeddings, **sampling)
                tracker.mark("diffusion")
                restore_pair(embeddings, embeddings["single"].device)
                confidence = model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                distogram = model.distogram_head(batch, embeddings)
                out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
                out.update(model.confidence_scores(batch, confidence))
                tracker.mark("heads")
            finally:
                close_pair(embeddings)
        else:
            precision = boltz2_model.Boltz2Precision(
                "native", backend=args.backend, band_rows=args.band_rows, trimul_band_rows=args.trimul_band
            )
            offload = parse_offload("pair:diffusion+confidence", BOLTZ2_RULES, mode="recompute")
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))

            def _mark_norm(name: str) -> None:
                tracker.mark("heads" if name == "confidence" else name)

            out = boltz2_model.fold(
                params,
                batch,
                recycling_steps=args.recycles,
                sampling_steps=args.steps,
                samples=args.samples,
                msa_indices=None,
                draws=draws,
                mode="recompute",
                precision=precision,
                config=config,
                offload=offload,
                phase_hook=_mark_norm,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
    if arm_name != "control_bf16" and counts["pf_blocks"] == 0:
        raise RuntimeError(f"{arm_name}: expected quantized Pairformer blocks, got pf_blocks=0 ({counts})")
    return out, tracker, float(wall), counts


def _config_sig(args, model_name: str, arm_name: str, case_name: str, tokens: int, seed: int) -> dict[str, Any]:
    return {
        "gate": "gate66b_l3",
        "model": model_name,
        "arm": arm_name,
        "bytes": list(L3_66B_ARMS[arm_name]),
        "backend": args.backend,
        "case": case_name,
        "tokens": int(tokens),
        "seed": int(seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "chunk_rows": int(args.chunk_rows),
        "emulated_precision_only": True,
    }


def _run_worker(args) -> int:
    arm_name = args.worker_arm
    model_name = args.worker_model
    args.model = model_name
    args.seed = int(args.worker_seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    sig = _config_sig(args, model_name, arm_name, args.worker_case, int(args.worker_tokens), args.seed)
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_total_gib = (
        round(float(torch.cuda.get_device_properties(device).total_memory) / GIB, 3)
        if device.type == "cuda"
        else None
    )
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate66b-{arm_name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": arm_name,
        "emulated_precision_only": True,
        "wire_bytes_per_pair": list(L3_66B_ARMS[arm_name]),
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "rng_device": "cpu",
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_total_gib": gpu_total_gib,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch_path = Path(args.worker_batch)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, batch_path, device)
        base_record["tokens"] = int(tokens_actual)

        out, tracker, wall, counts = _execute_cell_forward(model_name, params, config, batch, arm_name, args, device)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 66b E2E forward")

        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        phase_seconds = {
            pk: (round(float(pv["seconds"]), 6) if pv.get("seconds") is not None else None)
            for pk, pv in norm_phases.items()
        }
        phase_memory = {
            pk: {
                "peak_allocated_gib": (
                    round(float(pv["peak_allocated_gib"]), 6)
                    if pv.get("peak_allocated_gib") is not None
                    else None
                ),
                "peak_reserved_gib": (
                    round(float(pv["peak_reserved_gib"]), 6)
                    if pv.get("peak_reserved_gib") is not None
                    else None
                ),
            }
            for pk, pv in norm_phases.items()
        }
        all_alloc = [
            float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None
        ]
        all_resv = [
            float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None
        ]

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "phase_seconds": phase_seconds,
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phase_memory": phase_memory,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate66b_call_counts": counts,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "failure_class": None,
                "first_error_line": None,
                "tokens": record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        del params, config, batch, out
        gc.collect()
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        alloc_now = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6) if device.type == "cuda" else None
        resv_now = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6) if device.type == "cuda" else None
        record = {
            **base_record,
            "status": status,
            "failure_class": fclass,
            "first_error_line": fline,
            "timing": timing_summary([], warmup=False),
            "phase_seconds": {},
            "memory": {"peak_allocated_gib": alloc_now, "peak_reserved_gib": resv_now},
            "phase_memory": {},
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "coords_finite": False,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "tokens": base_record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        print(f"GATE66B_WORKER_FAILED [{status}] {model_name}/{arm_name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def _build_worker_cmd(args, model_name: str, arm_name: str, case, wl: dict[str, int], cell_dir: Path) -> list[str]:
    bpath = case.batch_for(model_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-model",
        model_name,
        "--worker-arm",
        arm_name,
        "--worker-seed",
        str(int(args.seed)),
        "--worker-case",
        case.name,
        "--worker-pdb-id",
        case.pdb_id or "",
        "--worker-tokens",
        str(case.tokens),
        "--worker-batch",
        "" if bpath is None else str(bpath),
        "--worker-fold-input",
        "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif",
        "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir",
        str(cell_dir),
        "--recycles",
        str(wl["recycles"]),
        "--steps",
        str(wl["steps"]),
        "--samples",
        str(wl["samples"]),
        "--band-rows",
        str(args.band_rows),
        "--trimul-band",
        str(args.trimul_band),
        "--chunk-rows",
        str(args.chunk_rows),
        "--device",
        args.device,
        "--backend",
        args.backend,
        "--out",
        str(args.out),
    ]
    if args.weights is not None:
        cmd.extend(["--weights", str(args.weights)])
    if args.resume:
        cmd.append("--resume")
    return cmd


def _run_cell_subprocess(args, model_name: str, arm_name: str, case, wl: dict[str, int], cell_dir: Path) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    w_args = argparse.Namespace(**vars(args))
    w_args.recycles, w_args.steps, w_args.samples = wl["recycles"], wl["steps"], wl["samples"]
    expected_sig = _config_sig(w_args, model_name, arm_name, case.name, case.tokens, int(args.seed))
    if args.resume and status_path.is_file() and record_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "fit" and existing.get("config_signature") == expected_sig:
            return existing

    status_path.unlink(missing_ok=True)
    cmd = _build_worker_cmd(args, model_name, arm_name, case, wl, cell_dir)
    timeout_s = None if args.cell_timeout_s <= 0 else float(args.cell_timeout_s)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
    (cell_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (cell_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))
    fclass, fline = bench_driver.classify_failure(f"{proc.stderr or ''}\n{proc.stdout or ''}", returncode=proc.returncode)
    status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
    doc = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "status": status,
        "failure_class": fclass,
        "first_error_line": fline,
        "tokens": case.tokens,
        "config_signature": expected_sig,
        "record_path": str(record_path),
    }
    bench_driver._write_json_atomic(status_path, doc)
    return doc


def evaluate_gate66b_verdict(
    summary_payload: dict[str, Any] | None,
    q3_payload: dict[str, Any] | None,
    *,
    tm_tol: float = 0.015,
    lddt_tol: float = 0.015,
    bond_margin: int = 5,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
    q3_vs_mxfp8_ratio: float = 1.10,
) -> dict[str, Any]:
    """Evaluate Gate 66b GO / NO-GO from Q3 stack replay and Level-3 E2E benchmark summary."""
    rows = (summary_payload or {}).get("rows", [])
    q3_models = (q3_payload or {}).get("models", {})
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_model.setdefault(str(row["model"]), {})[str(row["arm"])] = row

    models = sorted(set(by_model) | set(q3_models))
    if not models:
        return {"go": False, "verdict": "NO-GO", "reason": "no model records found", "models": {}}

    per_model: dict[str, Any] = {}
    all_ok = True
    for m in models:
        checks: dict[str, Any] = {}
        q3_ok = False
        q3_m = (q3_models.get(m) or {}).get("q3_replay") or {}
        if all(k in q3_m for k in ("r32_int4_i4lo", "raw_int4_i4lo", "mxfp8_i4lo_ro_bypass")):
            cand = q3_m["r32_int4_i4lo"]
            raw = q3_m["raw_int4_i4lo"]
            mx = q3_m["mxfp8_i4lo_ro_bypass"]
            p_beats_raw = cand["pair_rel_rmse"] < raw["pair_rel_rmse"]
            p_vs_mx = cand["pair_rel_rmse"] <= q3_vs_mxfp8_ratio * mx["pair_rel_rmse"]
            s_ok = True
            if cand.get("single_rel_rmse") is not None and mx.get("single_rel_rmse") is not None:
                s_ok = cand["single_rel_rmse"] <= q3_vs_mxfp8_ratio * max(mx["single_rel_rmse"], 0.01)
            q3_ok = bool(p_beats_raw and p_vs_mx and s_ok)
            checks["q3"] = {
                "pass": q3_ok,
                "r32_pair_rel_rmse": cand["pair_rel_rmse"],
                "raw_pair_rel_rmse": raw["pair_rel_rmse"],
                "mxfp8_ro_pair_rel_rmse": mx["pair_rel_rmse"],
                "r32_single_rel_rmse": cand.get("single_rel_rmse"),
                "mxfp8_ro_single_rel_rmse": mx.get("single_rel_rmse"),
            }
        else:
            checks["q3"] = {"pass": False, "reason": "missing required Q3 schedules"}

        l3_ok = False
        arms_m = by_model.get(m, {})
        if all(k in arms_m for k in ("control_bf16", "int4_i8lo_full", "r32_int4_i4lo")):
            ctrl = arms_m["control_bf16"]
            ref4 = arms_m["int4_i8lo_full"]
            cand = arms_m["r32_int4_i4lo"]
            raw = arms_m.get("raw_int4_i4lo")
            fit_ok = (
                cand.get("status") == "fit"
                and bool(cand.get("coords_finite"))
                and cand.get("geometry_status") == "ok"
            )
            tm_ok = False
            lddt_ok = False
            geom_ok = False
            raw_ok = True
            if fit_ok and all(x.get("tm_score") is not None for x in (ctrl, ref4, cand)):
                tm_floor = min(float(ctrl["tm_score"]), float(ref4["tm_score"])) - tm_tol
                tm_ok = float(cand["tm_score"]) >= tm_floor
            if fit_ok and all(x.get("lddt") is not None for x in (ctrl, ref4, cand)):
                lddt_floor = min(float(ctrl["lddt"]), float(ref4["lddt"])) - lddt_tol
                lddt_ok = float(cand["lddt"]) >= lddt_floor
            if fit_ok and all(
                x.get("bond_outliers_top") is not None and x.get("clashes_top") is not None
                for x in (ctrl, ref4, cand)
            ):
                bond_cap = max(int(ctrl["bond_outliers_top"]), int(ref4["bond_outliers_top"])) + bond_margin
                clash_cap = max(int(ctrl["clashes_top"]), int(ref4["clashes_top"])) * clash_ratio + clash_margin
                geom_ok = int(cand["bond_outliers_top"]) <= bond_cap and float(cand["clashes_top"]) <= clash_cap
            if raw is not None and raw.get("tm_score") is not None and cand.get("tm_score") is not None:
                raw_ok = float(cand["tm_score"]) >= float(raw["tm_score"]) - 0.005
            l3_ok = bool(fit_ok and tm_ok and lddt_ok and geom_ok and raw_ok)
            checks["l3"] = {
                "pass": l3_ok,
                "fit_ok": fit_ok,
                "tm_ok": tm_ok,
                "lddt_ok": lddt_ok,
                "geom_ok": geom_ok,
                "raw_ok": raw_ok,
                "tm_score": cand.get("tm_score"),
                "ctrl_tm_score": ctrl.get("tm_score"),
                "int4_i8lo_tm_score": ref4.get("tm_score"),
                "lddt": cand.get("lddt"),
                "clashes_top": cand.get("clashes_top"),
                "bond_outliers_top": cand.get("bond_outliers_top"),
            }
        else:
            checks["l3"] = {"pass": False, "reason": "missing required L3 arms"}

        model_ok = bool(q3_ok and l3_ok)
        per_model[m] = {"pass": model_ok, **checks}
        all_ok = all_ok and model_ok

    return {
        "gate": "gate66b",
        "go": all_ok,
        "verdict": "GO" if all_ok else "NO-GO",
        "models": per_model,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 66b: Warp-local R_32 4b+4b Q3 and Level-3 E2E verification")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--cases", default="2k_30gd")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default=",".join(DEFAULT_L3_ARMS))
    p.add_argument("--stage", default="q3_and_fold", choices=("q3", "fold", "q3_and_fold", "score", "all"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="triton", choices=("torch", "triton"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=float, default=7200.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", type=str, default=DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    # Hidden worker flags
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=SUPPORTED_MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="control_bf16", choices=tuple(L3_66B_ARMS), help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _run_worker(args)

    models = bench_driver.parse_csv_strings(args.models, flag_name="--models")
    bad_m = [m for m in models if m not in SUPPORTED_MODELS]
    if bad_m:
        raise ValueError(f"unsupported --models {bad_m}; expected subset of {SUPPORTED_MODELS}")
    arms = bench_driver.parse_csv_strings(args.arms, flag_name="--arms")
    bad_a = [a for a in arms if a not in L3_66B_ARMS]
    if bad_a:
        raise ValueError(f"unsupported --arms {bad_a}; expected subset of {tuple(L3_66B_ARMS)}")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")

    if args.dry:
        counts: dict[str, int] = {}
        orig = trunk_gpu.pairformer_stack
        with patch_pairformer_z_quantization("r32_int4_i4lo", counts):
            patched_ok = trunk_gpu.pairformer_stack is not orig
        restored_ok = trunk_gpu.pairformer_stack is orig
        args.out.mkdir(parents=True, exist_ok=True)
        dry_doc = {
            "gate": "gate66b",
            "mode": "dry",
            "hostname": socket.gethostname(),
            "models": models,
            "arms": arms,
            "cases": cases_filter,
            "stage": args.stage,
            "patched_ok": patched_ok and restored_ok,
            "q3_schedules": list(Q3_66B_SCHEDULES),
            "passed": bool(patched_ok and restored_ok),
        }
        bench_driver._write_json_atomic(args.out / "dry_summary.json", dry_doc)
        print(f"wrote {args.out / 'dry_summary.json'}")
        return 0

    cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=cases_filter)
    args.out.mkdir(parents=True, exist_ok=True)
    q3_path = args.out / "gate66b_q3_results.json"

    if args.stage in ("q3", "q3_and_fold", "all"):
        dev = torch.device(args.device)
        q3_models: dict[str, Any] = {}
        for m in models:
            res = run_q3_probe(
                m,
                case_dir=args.prepared_dir / cases[0].name,
                backend=args.backend,
                device=dev,
                weights_path=args.weights,
                seed=int(args.seed),
                chunk_rows=int(args.chunk_rows),
            )
            q3_models[m] = res
            q3r = res["q3_replay"]
            print(
                f"[gate66b-q3] {m}: r32_i4lo={q3r['r32_int4_i4lo']['pair_rel_rmse']:.5f} "
                f"r128_i4lo={q3r['r128_int4_i4lo']['pair_rel_rmse']:.5f} "
                f"raw_i4lo={q3r['raw_int4_i4lo']['pair_rel_rmse']:.5f} "
                f"mxfp8_ro={q3r['mxfp8_i4lo_ro_bypass']['pair_rel_rmse']:.5f} "
                f"int4_i8lo={q3r['int4_i8lo_full']['pair_rel_rmse']:.5f}",
                flush=True,
            )
        q3_doc = {
            "gate": "gate66b_q3",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "device": str(dev),
            "backend": args.backend,
            "case": cases[0].name,
            "seed": int(args.seed),
            "models": q3_models,
        }
        bench_driver._write_json_atomic(q3_path, q3_doc)
        print(f"[gate66b-q3] wrote {q3_path}", flush=True)

    if args.stage in ("fold", "q3_and_fold", "all"):
        for model_name in models:
            wl = bench_driver._effective_workload(args, model_name)
            for arm_name in arms:
                for case in cases:
                    st = _run_cell_subprocess(
                        args,
                        model_name,
                        arm_name,
                        case,
                        wl,
                        args.out / model_name / arm_name / case.name / f"seed-{int(args.seed)}",
                    )
                    print(f"[gate66b-l3] {model_name}/{arm_name}/{case.name}: {st.get('status')}", flush=True)

    if args.stage in ("score", "all"):
        payload = bench_driver._score_and_aggregate(
            out_dir=args.out,
            models=models,
            arms=arms,
            cases=cases,
            seeds=(int(args.seed),),
            usalign_bin=args.usalign,
            monlib_dir=args.monlib,
            ceilings=None,
        )
        q3_loaded = json.loads(q3_path.read_text(encoding="utf-8")) if q3_path.is_file() else None
        verdict = evaluate_gate66b_verdict(payload, q3_loaded)
        bench_driver._write_json_atomic(args.out / "gate66b_verdict.json", verdict)
        print(
            f"[gate66b-score] {len(payload['rows'])} row(s), verdict={verdict['verdict']} -> "
            f"{args.out / 'gate66b_verdict.json'}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
