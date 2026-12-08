"""Gate 61b Level-3 Real Whole-Model E2E Verification of INT8 Trunk TriMul + R32 INT8-QK TriAttn.

Runs isolated subprocess workers per ``(model, arm, case, seed)`` on ``af3`` and ``boltz2`` with resident BF16
trunks (and host-offloaded post-trunk diffusion/heads on 24 GiB GPUs), patching ``src.stacks.gpu`` without editing
``src/`` so every Pairformer, MSA, and confidence block (``C=128, D=32``) invokes the real GPU Triton kernels in
``benchmarks/kernels/gate61b_fused_int8_trunk_kernels.py``.

Scores heavy-atom mmCIF outputs against experimental references via ``resfold_benchmark._score_and_aggregate``
(USalign TM-score, BioIR CA lDDT, dashes/clashes, CCP4 bond/angle outliers, coord RMSD vs ``control_bf16``).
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
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import SUPPORTED_MODELS  # noqa: E402
from benchmarks.kernels.gate61b_fused_int8_trunk_kernels import (  # noqa: E402
    DEFAULT_INT8_TILES,
    DEFAULT_PERROW_INT8_TILE,
    fused_r64_int8_triangle_multiplication,
    perrow_int8_triangle_multiplication,
    r32_int8_qk_triangle_attention,
)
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
from src.stacks import gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

GIB = float(2**30)
DEFAULT_PREPARED_DIR = bench_driver.DEFAULT_PREPARED_DIR
DEFAULT_USALIGN = bench_driver.DEFAULT_USALIGN


@dataclass(frozen=True)
class Gate61bArm:
    name: str
    patch_trimul: bool
    trimul_block_k: int
    patch_triattn: bool
    trimul_use_r64: bool = True
    trimul_perrow: bool = False


L3_ARMS: dict[str, Gate61bArm] = {
    "control_bf16": Gate61bArm("control_bf16", False, 64, False),
    "trimul_r64_int8_1x64": Gate61bArm("trimul_r64_int8_1x64", True, 64, False),
    "trimul_r64_int8_1x128": Gate61bArm("trimul_r64_int8_1x128", True, 128, False),
    "trunk_r64_i8_64_triattn_qk_i8_r32": Gate61bArm("trunk_r64_i8_64_triattn_qk_i8_r32", True, 64, True),
    "trunk_r64_i8_128_triattn_qk_i8_r32": Gate61bArm("trunk_r64_i8_128_triattn_qk_i8_r32", True, 128, True),
    "trimul_nor64_int8_1x128": Gate61bArm("trimul_nor64_int8_1x128", True, 128, False, trimul_use_r64=False),
    "trunk_r64_i8_256_triattn_qk_i8_r32": Gate61bArm(
        "trunk_r64_i8_256_triattn_qk_i8_r32", True, 256, True, trimul_use_r64=True
    ),
    "trunk_r64_i8_perrow_triattn_qk_i8_r32": Gate61bArm(
        "trunk_r64_i8_perrow_triattn_qk_i8_r32", True, 0, True, trimul_use_r64=True, trimul_perrow=True
    ),
    "trunk_nor64_i8_perrow_triattn_qk_i8_r32": Gate61bArm(
        "trunk_nor64_i8_perrow_triattn_qk_i8_r32", True, 0, True, trimul_use_r64=False, trimul_perrow=True
    ),
}
DEFAULT_ARM_NAMES = (
    "control_bf16",
    "trimul_r64_int8_1x64",
    "trimul_r64_int8_1x128",
    "trunk_r64_i8_64_triattn_qk_i8_r32",
)


@contextlib.contextmanager
def patch_gate61b_trunk(arm_name: str, counts: dict[str, int]):
    """Context manager patching ``src.stacks.gpu`` triangle ops for Gate 61b E2E arms."""
    if arm_name not in L3_ARMS:
        raise ValueError(f"unknown arm {arm_name!r}; expected one of {tuple(L3_ARMS)}")
    cfg = L3_ARMS[arm_name]
    if not cfg.patch_trimul and not cfg.patch_triattn:
        yield
        return

    orig_tm = gpu.triangle_multiplication
    orig_ta = gpu.triangle_attention
    w_cache: dict[tuple[Any, ...], torch.Tensor] = {}

    def patched_tm(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if act.is_cuda and act.dtype == torch.bfloat16 and act.shape[-1] == 128:
            counts["trimul_int8"] += 1
            if cfg.trimul_perrow:
                return perrow_int8_triangle_multiplication(
                    act,
                    pair_mask,
                    w,
                    outgoing=outgoing,
                    fast_variance=conventions.triangle_multiplication_fast_variance,
                    band_rows=policy.trimul_band_rows,
                    residual=True,
                    use_r64=cfg.trimul_use_r64,
                )
            return fused_r64_int8_triangle_multiplication(
                act,
                pair_mask,
                w,
                outgoing=outgoing,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                band_rows=policy.trimul_band_rows,
                residual=True,
                block_k=cfg.trimul_block_k,
                use_r64=cfg.trimul_use_r64,
            )
        counts["trimul_fallback"] += 1
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def patched_ta(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        dim = int(w.q.shape[1]) // int(w.num_heads)
        if act.is_cuda and act.dtype == torch.bfloat16 and dim == 32:
            counts["triattn_int8"] += 1
            return r32_int8_qk_triangle_attention(
                act,
                pair_mask,
                w,
                transpose=transpose,
                band_rows=policy.band_rows,
                backend=policy.backend,
                w_cache=w_cache,
                rows=2,
                **conventions.triangle_attention(),
            )
        counts["triattn_fallback"] += 1
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    if cfg.patch_trimul:
        gpu.triangle_multiplication = patched_tm
    if cfg.patch_triattn:
        gpu.triangle_attention = patched_ta
    try:
        yield
    finally:
        gpu.triangle_multiplication = orig_tm
        gpu.triangle_attention = orig_ta


def _execute_cell_forward(
    model_name: str,
    params,
    config,
    batch: dict[str, torch.Tensor],
    arm: Gate61bArm,
    args,
    device: torch.device,
) -> tuple[dict[str, Any], e2e_driver._PhaseTracker, float, dict[str, int]]:
    tracker = e2e_driver._PhaseTracker(device)
    counts = {"trimul_int8": 0, "trimul_fallback": 0, "triattn_int8": 0, "triattn_fallback": 0}
    t0 = time.perf_counter()
    tracker.start_run()

    with patch_gate61b_trunk(arm.name, counts):
        if model_name == "af3":
            policy = FastPolicy(
                backend=args.backend, dtype=torch.bfloat16, band_rows=args.band_rows, trimul_band_rows=args.trimul_band
            )
            model = AF3Model(
                params, config, AF3PrecisionPolicy("official"), fast_policy=policy,
                offload_whole_trunk=False,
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
    if arm.patch_trimul and counts["trimul_int8"] == 0:
        raise RuntimeError(f"{arm.name}: expected INT8 TriMul invocations, got trimul_int8=0 ({counts})")
    if arm.patch_triattn and counts["triattn_int8"] == 0:
        raise RuntimeError(f"{arm.name}: expected INT8 TriAttn invocations, got triattn_int8=0 ({counts})")
    return out, tracker, float(wall), counts


def _config_sig(args, model_name: str, arm_name: str, case_name: str, tokens: int, seed: int) -> dict[str, Any]:
    arm = L3_ARMS[arm_name]
    trimul_tile = None
    if arm.patch_trimul:
        trimul_tile = dict(DEFAULT_PERROW_INT8_TILE) if arm.trimul_perrow else dict(DEFAULT_INT8_TILES[arm.trimul_block_k])
    sig: dict[str, Any] = {
        "gate": "gate61d_l3",
        "model": model_name,
        "arm": arm_name,
        "backend": args.backend,
        "case": case_name,
        "tokens": int(tokens),
        "seed": int(seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "triattn_rows": 2,
        "trimul_tile": trimul_tile,
    }
    if arm.trimul_perrow:
        sig["trimul_perrow"] = True
    if not arm.trimul_use_r64:
        sig["trimul_use_r64"] = False
    return sig


def _run_worker(args) -> int:
    arm = L3_ARMS[args.worker_arm]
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
    sig = _config_sig(args, model_name, arm.name, args.worker_case, int(args.worker_tokens), args.seed)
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
        "program": f"resfold-gate61b-{arm.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": arm.name,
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

        out, tracker, wall, counts = _execute_cell_forward(model_name, params, config, batch, arm, args, device)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 61b E2E forward")

        norm_phases = {
            bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()
        }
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
            "gate61b_call_counts": counts,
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
        print(f"GATE61B_WORKER_FAILED [{status}] {model_name}/{arm.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def _build_worker_cmd(args, model_name: str, arm_name: str, case, wl: dict[str, int], cell_dir: Path) -> list[str]:
    bpath = case.batch_for(model_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-model", model_name,
        "--worker-arm", arm_name,
        "--worker-seed", str(int(args.seed)),
        "--worker-case", case.name,
        "--worker-pdb-id", case.pdb_id or "",
        "--worker-tokens", str(case.tokens),
        "--worker-batch", "" if bpath is None else str(bpath),
        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir", str(cell_dir),
        "--recycles", str(wl["recycles"]),
        "--steps", str(wl["steps"]),
        "--samples", str(wl["samples"]),
        "--band-rows", str(args.band_rows),
        "--trimul-band", str(args.trimul_band),
        "--device", args.device,
        "--backend", args.backend,
        "--out", str(args.out),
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 61b Level-3 Real E2E INT8 Trunk Verification")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--cases", default="2k_30gd")
    p.add_argument("--models", default="boltz2,af3")
    p.add_argument("--arms", default=",".join(DEFAULT_ARM_NAMES))
    p.add_argument("--stage", default="all", choices=("fold", "score", "all"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="triton", choices=("torch", "triton"))
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=float, default=7200.0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", type=str, default=DEFAULT_USALIGN)
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    # Hidden worker options
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=SUPPORTED_MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="control_bf16", choices=tuple(L3_ARMS), help=argparse.SUPPRESS)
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
    bad_a = [a for a in arms if a not in L3_ARMS]
    if bad_a:
        raise ValueError(f"unsupported --arms {bad_a}; expected subset of {tuple(L3_ARMS)}")
    cases_filter = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")

    if args.dry:
        counts = {"trimul_int8": 0, "trimul_fallback": 0, "triattn_int8": 0, "triattn_fallback": 0}
        with patch_gate61b_trunk("trunk_r64_i8_64_triattn_qk_i8_r32", counts):
            patched_ok = gpu.triangle_multiplication is not None and gpu.triangle_attention is not None
        args.out.mkdir(parents=True, exist_ok=True)
        dry_doc = {
            "gate": "gate61b_l3",
            "mode": "dry",
            "hostname": socket.gethostname(),
            "models": models,
            "arms": arms,
            "cases": cases_filter,
            "stage": args.stage,
            "patched_ok": patched_ok,
            "passed": True,
        }
        bench_driver._write_json_atomic(args.out / "dry_summary.json", dry_doc)
        print(f"wrote {args.out / 'dry_summary.json'}")
        return 0

    cases = bench_driver.discover_cases(prepared_dir=args.prepared_dir, cases_filter=cases_filter)
    if args.stage in ("fold", "all"):
        args.out.mkdir(parents=True, exist_ok=True)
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
                    print(f"[gate61b-l3] {model_name}/{arm_name}/{case.name}: {st.get('status')}", flush=True)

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
        print(f"gate61b-l3 summary: {len(payload['rows'])} row(s) -> {args.out / 'summary' / 'benchmark_summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
