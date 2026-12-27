"""Gate 108 Stage 2a: Standalone Pinned ``HostStack`` ``L_orb`` Parity, Determinism, and Overlap Probe.

Verifies double-buffered pinned ``HostStack`` streaming for factored ``L_orb`` diffusion logits across
AlphaFold 3 and Boltz-2 with zero new CUDA kernels:

  - ``--stage check``: fast CPU exactness, non-32-aligned padding, multi-step buffer reuse, Concept 12
    Table 3.3 policy routing, and ``active_pinned_bytes() == 0`` lifecycle verification.
  - ``--stage parity_gpu``: real GPU parity, ``10/10`` bit-determinism, paired A/B step timing
    (alternating order after untimed warm-up, reporting median, repeat count, spread, and SM clock),
    and separate ``src/runtime/offload_events.py`` copy-vs-compute overlap telemetry for ``HostStack``
    (``l_orb_offload="always"``, ``prefetch_depth=1``) against GPU-resident ``L_orb``
    (``l_orb_offload="never"``) on the exact same inputs and weights.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES, allocator_in_effect  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate104_symfold_whole_bench as gate104  # noqa: E402
from benchmarks.accuracy._gate108_host_l_orb import (  # noqa: E402
    DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    DEFAULT_L_ORB_PREFETCH_DEPTH,
    GIB,
    active_pinned_bytes,
    estimate_l_orb_bytes,
    should_offload_l_orb,
    summarize_l_orb_offload_events,
    validate_l_orb_offload_policy,
)
from benchmarks.kernels.cute_profile_ab import _git_head, _query_gpu_telemetry  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.models.af3 import diffusion as af3_dm  # noqa: E402
from src.models.af3.weights import ParamScope as AF3ParamScope  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2.config import Boltz2Config  # noqa: E402
from src.runtime.offload_events import Recorder as OffloadEventRecorder  # noqa: E402
from src.runtime.offload_events import set_recorder as set_offload_recorder  # noqa: E402

VALID_STAGES: tuple[str, ...] = ("check", "parity_gpu")
VALID_MODELS: tuple[str, ...] = ("af3", "boltz2")

# Concept 12 Table 3.3 policy routing reference shapes (24 layers, 16 heads, BF16, 16 GiB threshold).
CONCEPT12_TABLE33_SHAPES: tuple[tuple[str, int, int, int, int, int, torch.dtype, bool], ...] = (
    ("4k_10fd", 24, 16, 2, 1901, 1904, torch.bfloat16, False),
    ("8k_8vb4", 24, 16, 12, 688, 688, torch.bfloat16, False),
    ("16k_8wht", 24, 16, 28, 577, 584, torch.bfloat16, False),
    ("32k_9e7z", 24, 16, 60, 548, 552, torch.bfloat16, False),
    ("24k_9k09", 24, 16, 6, 3872, 3872, torch.bfloat16, True),
    ("16k_m2", 24, 16, 2, 8192, 8192, torch.bfloat16, True),
    ("24k_m4", 24, 16, 4, 6144, 6144, torch.bfloat16, True),
)


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _read_peaks(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    torch.cuda.synchronize(device)
    alloc = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6)
    res = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6)
    return alloc, res


def _live_alloc_gib(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    torch.cuda.synchronize(device)
    return round(float(torch.cuda.memory_allocated(device)) / GIB, 6)


def _error_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, Any]:
    diff = got.float() - ref.float()
    max_abs = float(diff.abs().max().item())
    ref_norm = max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))
    rel_rmse = float(torch.linalg.vector_norm(diff).item()) / ref_norm
    return {
        "max_abs": max_abs,
        "rel_rmse": rel_rmse,
        "bit_exact": bool(torch.equal(got, ref)),
    }


def _round_stats(samples_ms: Sequence[float]) -> dict[str, Any]:
    vals = [float(x) for x in samples_ms]
    med = statistics.median(vals)
    lo, hi = min(vals), max(vals)
    return {
        "repeats": len(vals),
        "median_ms": round(med, 4),
        "min_ms": round(lo, 4),
        "max_ms": round(hi, 4),
        "spread_ms": round(hi - lo, 4),
        "samples_ms": [round(v, 4) for v in vals],
    }


# ------------------------------------------------------------------ Stage: check (Fast CPU Exactness + Policy + Lifecycle)


def run_stage_check() -> dict[str, Any]:
    """Run fast CPU checks: policy routing, AF3/Boltz-2 bit-exactness, pad safety, reuse, and cleanup."""
    torch.manual_seed(108)
    cpu = torch.device("cpu")

    # 1. Policy routing across all 7 Concept 12 Table 3.3 shapes
    policy_rows: list[dict[str, Any]] = []
    for name, layers, heads, k_orb, unit_len, l_stride, dt, exp in CONCEPT12_TABLE33_SHAPES:
        gib = round(float(estimate_l_orb_bytes(layers, heads, k_orb, unit_len, l_stride, dt)) / GIB, 3)
        got = should_offload_l_orb(
            layers, heads, k_orb, unit_len, l_stride, dt,
            mode="auto", max_gib=DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
        )
        assert got is exp, f"policy mismatch on {name}: got {got}, expected {exp} ({gib} GiB)"
        assert should_offload_l_orb(layers, heads, k_orb, unit_len, l_stride, dt, mode="never") is False
        assert should_offload_l_orb(layers, heads, k_orb, unit_len, l_stride, dt, mode="always") is True
        policy_rows.append({"shape": name, "l_orb_gib": gib, "offload_auto": got})

    parity_rows: dict[str, dict[str, Any]] = {}

    # 2. AF3 synthetic bit-exact check: smallest (M=2, L=4) and non-32-aligned (M=3, L=19, l_stride=32)
    af3_params = gate104._make_tiny_af3_diffusion_params(seed=1081)
    af3_head = AF3ParamScope(af3_params, af3_dm.HEAD_SCOPE)
    for tag, m_copies, unit_len, l_stride, l_dt in (
        ("af3_m2_l4_bf16", 2, 4, 8, torch.bfloat16),
        ("af3_m3_l19_s32_fp32", 3, 19, 32, torch.float32),
    ):
        batch = gate104._make_tiny_af3_sym_batch(m_copies, unit_len, pad_extra=2, seed=1081 + unit_len)
        layout = gate104.build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_relsym=True)
        assert layout is not None
        z_orb = torch.randn((layout.k_orb, unit_len, unit_len, 32), dtype=torch.float32) * 0.3
        pair_dense = torch.zeros((layout.n_pad, layout.n_pad, 32), dtype=torch.float32)
        gate104.expand_orbit_layout_to_pair(z_orb, pair_dense, layout)
        emb = {"pair": pair_dense, "single": torch.randn((layout.n_pad, 32), dtype=torch.float32) * 0.3}
        st_gpu = gate104.af3_diffusion_static_orbit(
            af3_head, batch, emb, layout=layout, l_orb_dtype=l_dt, use_cyclic_relsym=True,
            attention_backend="torch", token_bias_projection="triton",
            l_orb_offload="never", l_orb_stride=l_stride,
        )
        st_host = gate104.af3_diffusion_static_orbit(
            af3_head, batch, emb, layout=layout, l_orb_dtype=l_dt, use_cyclic_relsym=True,
            attention_backend="torch", token_bias_projection="triton",
            l_orb_offload="always", l_orb_prefetch_depth=1, l_orb_stride=l_stride,
        )
        assert isinstance(st_gpu.token_pair_logits, gate104.OrbitTokenLogits)
        assert isinstance(st_host.token_pair_logits, gate104.OrbitTokenLogits)
        host_l = st_host.token_pair_logits.host_l_orb
        assert host_l is not None and not host_l.pinned
        try:
            act = torch.randn((2, layout.n_pad, 64), dtype=torch.float32) * 0.3
            sc = torch.randn((layout.n_pad, 32), dtype=torch.float32) * 0.3
            mask = batch["seq_mask"].float().expand(2, layout.n_pad)
            buf_ptrs = [b.data_ptr() for b in host_l.ensure_buffers(cpu)]
            max_step_err = 0.0
            for step in range(3):
                step_act = act + 0.05 * step
                out_gpu = gate104.af3_diffusion_transformer_orbit(
                    af3_head.child("transformer"), step_act, mask, sc, st_gpu.token_pair_logits,
                    attention_backend="torch",
                )
                out_host = gate104.af3_diffusion_transformer_orbit(
                    af3_head.child("transformer"), step_act, mask, sc, st_host.token_pair_logits,
                    attention_backend="torch",
                )
                assert [b.data_ptr() for b in host_l.ensure_buffers(cpu)] == buf_ptrs
                err = _error_metrics(out_host, out_gpu)
                assert err["max_abs"] == 0.0 and err["bit_exact"], f"{tag} step {step} mismatch: {err}"
                max_step_err = max(max_step_err, err["max_abs"])
            parity_rows[tag] = {"max_abs": max_step_err, "steps": 3, "bit_exact": True}
        finally:
            st_host.token_pair_logits.close()
        assert host_l.closed and host_l.buffers is None
        assert active_pinned_bytes() == 0

    # 3. Boltz-2 synthetic bit-exact check: smallest (M=2, L=4) and non-32-aligned (M=3, L=19, l_stride=32)
    b2_cfg = Boltz2Config(
        token_s=16, token_z=16, atom_s=16, atom_z=8,
        atom_encoder_depth=1, atom_decoder_depth=1, atom_heads=2,
        token_transformer_depth=2, token_transformer_heads=4,
        atoms_per_window_queries=8, atoms_per_window_keys=16,
    )
    b2_params = gate104._make_tiny_boltz2_diffusion_params(b2_cfg, seed=1082)
    for tag, m_copies, unit_len, l_stride, l_dt in (
        ("boltz2_m2_l4_bf16", 2, 4, 8, torch.bfloat16),
        ("boltz2_m3_l19_s32_fp32", 3, 19, 32, torch.float32),
    ):
        feats = gate104._make_tiny_boltz2_sym_batch(m_copies, unit_len, b2_cfg, pad_extra=2, seed=1082 + unit_len)
        layout = gate104.build_orbit_layout_from_batch("boltz2", feats, device=cpu, use_cyclic_relsym=True)
        assert layout is not None
        z_orb = torch.randn((layout.k_orb, unit_len, unit_len, b2_cfg.token_z), dtype=torch.float32) * 0.3
        z_dense = torch.zeros((layout.n_pad, layout.n_pad, b2_cfg.token_z), dtype=torch.float32)
        gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
        s_tr = torch.randn((1, layout.n_pad, b2_cfg.token_s), dtype=torch.float32) * 0.3
        cond_gpu = gate104.boltz2_diffusion_conditioning_orbit(
            b2_params, s_tr, z_dense, None, feats, layout=layout, l_orb_dtype=l_dt, use_cyclic_relsym=True,
            backend="torch", config=b2_cfg, l_orb_offload="never", l_orb_stride=l_stride,
        )
        cond_host = gate104.boltz2_diffusion_conditioning_orbit(
            b2_params, s_tr, z_dense, None, feats, layout=layout, l_orb_dtype=l_dt, use_cyclic_relsym=True,
            backend="torch", config=b2_cfg, l_orb_offload="always", l_orb_prefetch_depth=1, l_orb_stride=l_stride,
        )
        host_l = cond_host.host_l_orb
        assert host_l is not None and not host_l.pinned
        try:
            a_in = torch.randn((2, layout.n_pad, 2 * b2_cfg.token_s), dtype=torch.float32) * 0.3
            s_in = torch.randn((2, layout.n_pad, 2 * b2_cfg.token_s), dtype=torch.float32) * 0.3
            mask_in = feats["token_pad_mask"].repeat_interleave(2, 0).float()
            tt_scope = b2_params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer")
            buf_ptrs = [b.data_ptr() for b in host_l.ensure_buffers(cpu)]
            max_step_err = 0.0
            for step in range(3):
                out_gpu = gate104.boltz2_token_transformer_orbit(
                    tt_scope, a_in + 0.05 * step, s_in, cond_gpu, mask_in, multiplicity=2,
                )
                out_host = gate104.boltz2_token_transformer_orbit(
                    tt_scope, a_in + 0.05 * step, s_in, cond_host, mask_in, multiplicity=2,
                )
                assert [b.data_ptr() for b in host_l.ensure_buffers(cpu)] == buf_ptrs
                err = _error_metrics(out_host, out_gpu)
                assert err["max_abs"] == 0.0 and err["bit_exact"], f"{tag} step {step} mismatch: {err}"
                max_step_err = max(max_step_err, err["max_abs"])
            parity_rows[tag] = {"max_abs": max_step_err, "steps": 3, "bit_exact": True}
        finally:
            cond_host.close()
        assert host_l.closed and host_l.buffers is None
        assert active_pinned_bytes() == 0

    # 4. Mid-run exception cleanup check via patch_gate104_stage1_runtime
    feats_exc = gate104._make_tiny_boltz2_sym_batch(2, 4, b2_cfg, pad_extra=1, seed=1083)
    lay_exc = gate104.build_orbit_layout_from_batch("boltz2", feats_exc, device=cpu, use_cyclic_relsym=True)
    assert lay_exc is not None
    z_exc = torch.zeros((lay_exc.n_pad, lay_exc.n_pad, b2_cfg.token_z), dtype=torch.float32)
    s_exc = torch.zeros((1, lay_exc.n_pad, b2_cfg.token_s), dtype=torch.float32)
    captured_host = None
    try:
        with gate104.patch_gate104_stage1_runtime(
            "boltz2", layout=lay_exc, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
            patch_pairformer=False, l_orb_offload="always", l_orb_prefetch_depth=1,
        ):
            cond_exc = boltz2_dm.diffusion_conditioning(
                b2_params, s_exc, z_exc, None, feats_exc, mode="store", backend="torch", config=b2_cfg,
            )
            assert isinstance(cond_exc, gate104.OrbitDiffusionConditioning)
            captured_host = cond_exc.host_l_orb
            assert captured_host is not None and not captured_host.closed
            raise RuntimeError("injected mid-run fault")
    except RuntimeError as exc:
        assert "injected mid-run fault" in str(exc)
    assert captured_host is not None and captured_host.closed and active_pinned_bytes() == 0

    doc = {
        "gate": "gate108_stage2a_check",
        "status": "PASS",
        "commit": _git_head(),
        "policy_rows": policy_rows,
        "cpu_parity": parity_rows,
        "active_pinned_bytes_after": active_pinned_bytes(),
    }
    print(json.dumps(doc, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ Stage: parity_gpu (GPU Parity + 10/10 Determinism + Overlap)


def _validate_backend_for_device(backend: str, device: torch.device) -> str:
    """Reject GPU-only backends on CPU instead of falling back silently under a GPU label."""
    if backend == "cute" and device.type != "cuda":
        raise RuntimeError(
            f"--l-orb-backend 'cute' requires a CUDA device, got --device {str(device)!r}; no fallback"
        )
    if backend == "triton" and device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"--l-orb-backend 'triton' requires a CUDA device (or TRITON_INTERPRET=1), "
            f"got --device {str(device)!r}; no fallback"
        )
    return backend


def _prepare_model_fixture(
    model_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Prepare paired inputs/weights for AF3 or Boltz-2 (real case checkpoint or explicit synthetic smoke)."""
    g = torch.Generator(device="cpu").manual_seed(int(args.seed))
    samples = int(args.samples)
    l_orb_dtype = gate104._parse_l_orb_dtype(args.l_orb_dtype)
    eff_backend = _validate_backend_for_device(str(args.l_orb_backend), device)

    if args.synthetic:
        m_copies = int(args.m_copies)
        unit_len = int(args.unit_len)
        if model_name == "af3":
            params = gate104._make_tiny_af3_diffusion_params(seed=int(args.seed)).to(device)
            head = AF3ParamScope(params, af3_dm.HEAD_SCOPE)
            batch_cpu = gate104._make_tiny_af3_sym_batch(m_copies, unit_len, pad_extra=2, seed=int(args.seed))
            batch = {k: v.to(device) for k, v in batch_cpu.items()}
            layout = gate104.build_orbit_layout_from_batch(
                "af3", batch, device=device, use_cyclic_relsym=bool(args.use_cyclic_relsym),
            )
            assert layout is not None
            c_pair, c_single, c_tok = 32, 32, 64
            z_orb = (torch.randn((layout.k_orb, unit_len, unit_len, c_pair), generator=g) * 0.3).to(device)
            pair_dense = torch.zeros((layout.n_pad, layout.n_pad, c_pair), device=device, dtype=torch.float32)
            gate104.expand_orbit_layout_to_pair(z_orb, pair_dense, layout)
            single = (torch.randn((layout.n_pad, c_single), generator=g) * 0.3).to(device)
            act = (torch.randn((samples, layout.n_pad, c_tok), generator=g) * 0.3).to(device)
            sc = (torch.randn((layout.n_pad, c_single), generator=g) * 0.3).to(device)
            mask = batch["seq_mask"].float().expand(samples, layout.n_pad)
            return {
                "input_source": "synthetic",
                "case": f"synthetic_M{m_copies}_L{unit_len}",
                "layout": layout,
                "l_orb_dtype": l_orb_dtype,
                "backend": eff_backend,
                "head": head,
                "batch": batch,
                "embeddings": {"pair": pair_dense, "single": single},
                "act": act,
                "single_cond": sc,
                "mask": mask,
                "num_head": 16,
            }

        b2_cfg = Boltz2Config(
            token_s=16, token_z=16, atom_s=16, atom_z=8,
            atom_encoder_depth=1, atom_decoder_depth=1, atom_heads=2,
            token_transformer_depth=4, token_transformer_heads=4,
            atoms_per_window_queries=8, atoms_per_window_keys=16,
        )
        params = gate104._make_tiny_boltz2_diffusion_params(b2_cfg, seed=int(args.seed)).to(device)
        feats_cpu = gate104._make_tiny_boltz2_sym_batch(m_copies, unit_len, b2_cfg, pad_extra=2, seed=int(args.seed))
        feats = {k: v.to(device) for k, v in feats_cpu.items()}
        layout = gate104.build_orbit_layout_from_batch(
            "boltz2", feats, device=device, use_cyclic_relsym=bool(args.use_cyclic_relsym),
        )
        assert layout is not None
        z_orb = (torch.randn((layout.k_orb, unit_len, unit_len, b2_cfg.token_z), generator=g) * 0.3).to(device)
        z_dense = torch.zeros((layout.n_pad, layout.n_pad, b2_cfg.token_z), device=device, dtype=torch.float32)
        gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
        s_tr = (torch.randn((1, layout.n_pad, b2_cfg.token_s), generator=g) * 0.3).to(device)
        a_in = (torch.randn((samples, layout.n_pad, 2 * b2_cfg.token_s), generator=g) * 0.3).to(device)
        s_in = (torch.randn((samples, layout.n_pad, 2 * b2_cfg.token_s), generator=g) * 0.3).to(device)
        mask_in = feats["token_pad_mask"].repeat_interleave(samples, 0).float()
        return {
            "input_source": "synthetic",
            "case": f"synthetic_M{m_copies}_L{unit_len}",
            "layout": layout,
            "l_orb_dtype": l_orb_dtype,
            "backend": eff_backend,
            "params": params,
            "config": b2_cfg,
            "feats": feats,
            "s_trunk": s_tr,
            "z_trunk": z_dense,
            "a_in": a_in,
            "s_in": s_in,
            "mask_in": mask_in,
            "multiplicity": samples,
        }

    # Real case batch + real model checkpoint weights.
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), [str(args.case)])
    case = cases[0]
    bpath = case.batch_for(model_name)
    if bpath is None:
        raise FileNotFoundError(f"no {model_name} batch found for case {case.name}")
    wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
    assert wpath is not None
    ns = argparse.Namespace(
        model=model_name, weights=args.weights, backend=eff_backend,
        seed=int(args.seed), band_rows=64, trimul_band=256,
    )
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, _tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
    layout = gate104.build_orbit_layout_from_batch(
        model_name, batch, device=device, use_cyclic_relsym=bool(args.use_cyclic_relsym),
    )
    if layout is None:
        raise ValueError(f"case {case.name} has M_gcd < 2 (no symmetry layout)")

    if model_name == "af3":
        head = AF3ParamScope(params, af3_dm.HEAD_SCOPE)
        c_pair, c_single, c_tok = 128, 384, 768
        # Build compact OrbitPair-equivalent dense tensor only at Z_orb size via HostGrid if large, or directly on GPU.
        z_orb = (torch.randn((layout.k_orb, layout.unit_len, layout.unit_len, c_pair), generator=g) * 0.2).to(device)
        pair_dense = torch.zeros((layout.n_pad, layout.n_pad, c_pair), device=device, dtype=torch.bfloat16)
        gate104.expand_orbit_layout_to_pair(z_orb, pair_dense, layout)
        del z_orb
        single = (torch.randn((layout.n_pad, c_single), generator=g) * 0.2).to(device)
        act = (torch.randn((samples, layout.n_pad, c_tok), generator=g) * 0.2).to(device)
        sc = (torch.randn((layout.n_pad, c_single), generator=g) * 0.2).to(device)
        mask = batch["seq_mask"].float().expand(samples, layout.n_pad)
        return {
            "input_source": f"real_case_weights:{case.name}",
            "case": case.name,
            "layout": layout,
            "l_orb_dtype": l_orb_dtype,
            "backend": eff_backend,
            "head": head,
            "batch": batch,
            "embeddings": {"pair": pair_dense, "single": single},
            "act": act,
            "single_cond": sc,
            "mask": mask,
            "num_head": 16,
        }

    z_orb = (torch.randn((layout.k_orb, layout.unit_len, layout.unit_len, config.token_z), generator=g) * 0.2).to(device)
    z_dense = torch.zeros((layout.n_pad, layout.n_pad, config.token_z), device=device, dtype=torch.bfloat16)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
    del z_orb
    s_tr = (torch.randn((1, layout.n_pad, config.token_s), generator=g) * 0.2).to(device)
    a_in = (torch.randn((samples, layout.n_pad, 2 * config.token_s), generator=g) * 0.2).to(device)
    s_in = (torch.randn((samples, layout.n_pad, 2 * config.token_s), generator=g) * 0.2).to(device)
    mask_in = batch["token_pad_mask"].repeat_interleave(samples, 0).float()
    return {
        "input_source": f"real_case_weights:{case.name}",
        "case": case.name,
        "layout": layout,
        "l_orb_dtype": l_orb_dtype,
        "backend": eff_backend,
        "params": params,
        "config": config,
        "feats": batch,
        "s_trunk": s_tr,
        "z_trunk": z_dense,
        "a_in": a_in,
        "s_in": s_in,
        "mask_in": mask_in,
        "multiplicity": samples,
    }


def _run_model_parity_and_overlap(
    model_name: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Run Stage 2a parity, 10/10 determinism, A/B step timing, and offload_events overlap for one model."""
    fix = _prepare_model_fixture(model_name, args, device)
    layout: gate104.OrbitLayout = fix["layout"]
    l_orb_dtype: torch.dtype = fix["l_orb_dtype"]
    eff_backend: str = fix["backend"]
    prefetch_depth = int(args.prefetch_depth)
    det_iters = int(args.determinism_iters)
    warmup = int(args.warmup)
    repeats = int(args.repeats)
    profile_steps = int(args.profile_steps)

    # 1. Build HostStack L_orb (always) FIRST so its conditioning peak is never inflated by GPU-res L_orb,
    #    then build GPU-resident L_orb (never) on exact same inputs/weights for paired parity & A/B timing.
    host_l_orb = None
    try:
        _reset_peak(device)
        live_before_host = _live_alloc_gib(device)
        t_build_host0 = time.perf_counter()
        if model_name == "af3":
            static_host = gate104.af3_diffusion_static_orbit(
                fix["head"], fix["batch"], fix["embeddings"],
                layout=layout, l_orb_dtype=l_orb_dtype, use_cyclic_relsym=bool(args.use_cyclic_relsym),
                attention_backend=eff_backend, token_bias_projection="triton",
                l_orb_offload="always", l_orb_prefetch_depth=prefetch_depth,
            )
            tok_host = static_host.token_pair_logits
            assert isinstance(tok_host, gate104.OrbitTokenLogits) and tok_host.host_l_orb is not None
            host_l_orb = tok_host.host_l_orb
        else:
            cond_host = gate104.boltz2_diffusion_conditioning_orbit(
                fix["params"], fix["s_trunk"], fix["z_trunk"], None, fix["feats"],
                layout=layout, l_orb_dtype=l_orb_dtype, use_cyclic_relsym=bool(args.use_cyclic_relsym),
                mode="store", backend=eff_backend, config=fix["config"],
                l_orb_offload="always", l_orb_prefetch_depth=prefetch_depth,
            )
            assert cond_host.host_l_orb is not None
            host_l_orb = cond_host.host_l_orb
        _sync(device)
        cond_host_s = time.perf_counter() - t_build_host0
        cond_host_alloc, cond_host_res = _read_peaks(device)
        cond_host_delta = (
            round(cond_host_alloc - live_before_host, 6)
            if (cond_host_alloc is not None and live_before_host is not None)
            else None
        )

        _reset_peak(device)
        live_before_gpu = _live_alloc_gib(device)
        t_build_gpu0 = time.perf_counter()
        if model_name == "af3":
            static_gpu = gate104.af3_diffusion_static_orbit(
                fix["head"], fix["batch"], fix["embeddings"],
                layout=layout, l_orb_dtype=l_orb_dtype, use_cyclic_relsym=bool(args.use_cyclic_relsym),
                attention_backend=eff_backend, token_bias_projection="triton",
                l_orb_offload="never",
            )
            tok_gpu = static_gpu.token_pair_logits
            assert isinstance(tok_gpu, gate104.OrbitTokenLogits) and tok_gpu.l_orb is not None
            l_orb_gib = round(float(tok_gpu.l_orb.numel() * tok_gpu.l_orb.element_size()) / GIB, 4)

            def _run_gpu() -> torch.Tensor:
                return gate104.af3_diffusion_transformer_orbit(
                    fix["head"].child("transformer"), fix["act"], fix["mask"], fix["single_cond"],
                    tok_gpu, num_head=fix["num_head"], attention_backend=eff_backend,
                )

            def _run_host() -> torch.Tensor:
                return gate104.af3_diffusion_transformer_orbit(
                    fix["head"].child("transformer"), fix["act"], fix["mask"], fix["single_cond"],
                    tok_host, num_head=fix["num_head"], attention_backend=eff_backend,
                )
        else:
            cond_gpu = gate104.boltz2_diffusion_conditioning_orbit(
                fix["params"], fix["s_trunk"], fix["z_trunk"], None, fix["feats"],
                layout=layout, l_orb_dtype=l_orb_dtype, use_cyclic_relsym=bool(args.use_cyclic_relsym),
                mode="store", backend=eff_backend, config=fix["config"],
                l_orb_offload="never",
            )
            assert cond_gpu.l_orb is not None
            l_orb_gib = round(float(cond_gpu.l_orb.numel() * cond_gpu.l_orb.element_size()) / GIB, 4)
            tt_scope = fix["params"].scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer")

            def _run_gpu() -> torch.Tensor:
                return gate104.boltz2_token_transformer_orbit(
                    tt_scope, fix["a_in"], fix["s_in"], cond_gpu, fix["mask_in"], multiplicity=fix["multiplicity"],
                )

            def _run_host() -> torch.Tensor:
                return gate104.boltz2_token_transformer_orbit(
                    tt_scope, fix["a_in"], fix["s_in"], cond_host, fix["mask_in"], multiplicity=fix["multiplicity"],
                )

        _sync(device)
        cond_gpu_s = time.perf_counter() - t_build_gpu0
        cond_gpu_alloc, cond_gpu_res = _read_peaks(device)
        cond_gpu_delta = (
            round(cond_gpu_alloc - live_before_gpu, 6)
            if (cond_gpu_alloc is not None and live_before_gpu is not None)
            else None
        )
        # Release trunk pair input before transformer determinism/timing/overlap passes.
        if model_name == "af3":
            fix["embeddings"].pop("pair", None)
        else:
            fix.pop("z_trunk", None)
        host_stack_gib = round(host_l_orb.host_gib, 4)
        gpu_buf_gib = round(host_l_orb.gpu_buffer_gib, 4)
        pinned_active_during = active_pinned_bytes()
        if device.type == "cuda":
            assert host_l_orb.pinned and pinned_active_during >= host_l_orb.host_nbytes

        # 2. Pre-check + 10/10 bit-determinism on HostStack BEFORE any error ratio or timing
        out_host_0 = _run_host()
        _sync(device)
        if not bool(out_host_0.isfinite().all().item()):
            raise RuntimeError(f"{model_name} HostStack output is nonfinite")
        det_matches = 1
        for _ in range(max(1, det_iters - 1)):
            out_host_i = _run_host()
            _sync(device)
            if torch.equal(out_host_i, out_host_0):
                det_matches += 1
            else:
                raise RuntimeError(
                    f"{model_name} HostStack nondeterministic: max_abs="
                    f"{float((out_host_i.float() - out_host_0.float()).abs().max().item())}"
                )

        # 3. Exact parity vs GPU-resident L_orb (call twice to mirror cached direct launch path)
        _ = _run_gpu()
        out_gpu = _run_gpu()
        _sync(device)
        parity = _error_metrics(out_host_0, out_gpu)
        del out_host_0, out_gpu

        # 4. Paired A/B step timing (untimed warm-up in both orders + alternating rounds)
        for _ in range(max(1, warmup)):
            _ = _run_gpu()
            _ = _run_host()
            _ = _run_host()
            _ = _run_gpu()
        _sync(device)

        gpu_times_ms: list[float] = []
        host_times_ms: list[float] = []
        gpu_telem_samples: list[dict[str, Any]] = []
        for r in range(max(1, repeats)):
            order = ("gpu", "host") if (r % 2 == 0) else ("host", "gpu")
            for variant in order:
                _sync(device)
                t0 = time.perf_counter()
                out_v = _run_gpu() if variant == "gpu" else _run_host()
                _sync(device)
                dt_ms = (time.perf_counter() - t0) * 1e3
                del out_v
                if variant == "gpu":
                    gpu_times_ms.append(dt_ms)
                else:
                    host_times_ms.append(dt_ms)
            if device.type == "cuda":
                gpu_telem_samples.append(_query_gpu_telemetry())

        gpu_stats = _round_stats(gpu_times_ms)
        host_stats = _round_stats(host_times_ms)
        med_gpu = float(gpu_stats["median_ms"])
        med_host = float(host_stats["median_ms"])
        overhead_pct = round(100.0 * (med_host - med_gpu) / med_gpu, 3) if med_gpu > 0.0 else None
        speed_ratio = round(med_gpu / med_host, 4) if med_host > 0.0 else None
        unresolved = abs(med_host - med_gpu) <= max(float(gpu_stats["spread_ms"]), float(host_stats["spread_ms"]))

        # 5. Separate offload_events.Recorder copy-vs-compute overlap profiling pass (CUDA only)
        overlap_tel: dict[str, Any] | None = None
        if device.type == "cuda":
            rec = OffloadEventRecorder()
            prev = set_offload_recorder(rec)
            try:
                _sync(device)
                rec.phase("l_orb_diffusion")
                for _ in range(max(1, profile_steps)):
                    out_p = _run_host()
                    del out_p
                _sync(device)
            finally:
                set_offload_recorder(prev)
            overlap_tel = summarize_l_orb_offload_events(rec, phase="l_orb_diffusion")
            overlap_tel["profile_steps"] = max(1, profile_steps)
    finally:
        if host_l_orb is not None:
            host_l_orb.close()

    assert host_l_orb is None or (host_l_orb.closed and host_l_orb.buffers is None)
    pinned_after = active_pinned_bytes()
    if pinned_after != 0:
        raise RuntimeError(f"pinned memory leak after close(): active_pinned_bytes={pinned_after}")

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model": model_name,
        "case": fix["case"],
        "input_source": fix["input_source"],
        "backend": eff_backend,
        "l_orb_dtype": gate104._dtype_label(l_orb_dtype),
        "m_copies": int(layout.m),
        "k_orb": int(layout.k_orb),
        "unit_len": int(layout.unit_len),
        "samples": int(args.samples),
        "prefetch_depth": prefetch_depth,
        "l_orb_gib": l_orb_gib,
        "l_orb_host_gib": host_stack_gib,
        "l_orb_gpu_buf_gib": gpu_buf_gib,
        "conditioning_gpu_res_s": round(cond_gpu_s, 4),
        "conditioning_host_s": round(cond_host_s, 4),
        "conditioning_gpu_res_peak_alloc_gib": cond_gpu_alloc,
        "conditioning_gpu_res_peak_res_gib": cond_gpu_res,
        "conditioning_gpu_res_delta_alloc_gib": cond_gpu_delta,
        "conditioning_host_peak_alloc_gib": cond_host_alloc,
        "conditioning_host_peak_res_gib": cond_host_res,
        "conditioning_host_delta_alloc_gib": cond_host_delta,
        "determinism_iters": det_iters,
        "determinism_matches": det_matches,
        "bit_deterministic": det_matches == det_iters,
        "parity": parity,
        "step_timing_gpu_res": gpu_stats,
        "step_timing_host_stack": host_stats,
        "step_overhead_pct": overhead_pct,
        "host_vs_gpu_speed_ratio": speed_ratio,
        "gap_unresolved_within_spread": unresolved,
        "overlap_telemetry": overlap_tel,
        "gpu_telemetry_samples": gpu_telem_samples,
        "gpu_telemetry_last": gpu_telem_samples[-1] if gpu_telem_samples else None,
        "active_pinned_bytes_during": pinned_active_during,
        "active_pinned_bytes_after": pinned_after,
    }


def _render_parity_markdown(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 108 Stage 2a — Pinned `HostStack` `L_orb` Parity & Overlap Probe",
        "",
        f"- **Commit:** `{doc.get('commit')}`",
        f"- **Host / GPU:** `{doc.get('hostname')}` / `{doc.get('gpu_name')}`",
        f"- **Allocator:** `{doc.get('allocator')}`",
        f"- **Device / Backend:** `{doc.get('device')}` / `{doc.get('l_orb_backend')}`",
        "",
        "| Model | Case | Input | L_orb (GiB) | GPU Buf (GiB) | Det | max_abs | GPU Step (ms) | Host Step (ms) | Overhead (%) | Load Wait (ms) | Overlap (%) | H2D (GiB/s) | Pinned Leak |",
        "| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in doc.get("results") or []:
        par = r.get("parity") or {}
        ov = r.get("overlap_telemetry") or {}
        g_ms = (r.get("step_timing_gpu_res") or {}).get("median_ms")
        h_ms = (r.get("step_timing_host_stack") or {}).get("median_ms")
        det_str = f"{r.get('determinism_matches')}/{r.get('determinism_iters')}"
        lines.append(
            f"| `{r['model']}` | `{r['case']}` | `{r['input_source']}` | "
            f"{r.get('l_orb_gib')} | {r.get('l_orb_gpu_buf_gib')} | `{det_str}` | "
            f"{par.get('max_abs', 0.0):.3e} | {g_ms} | {h_ms} | "
            f"{r.get('step_overhead_pct')} | {ov.get('load_wait_ms', '—')} | "
            f"{ov.get('overlap_pct', '—')} | {ov.get('achieved_h2d_gib_per_s', '—')} | "
            f"{r.get('active_pinned_bytes_after')} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_stage_parity_gpu(args: argparse.Namespace) -> dict[str, Any]:
    """Run Stage 2a GPU parity, 10/10 bit-determinism, A/B step timing, and overlap profiling."""
    validate_l_orb_offload_policy("always", DEFAULT_L_ORB_OFFLOAD_MAX_GIB, int(args.prefetch_depth))
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"--device {args.device!r} requested CUDA, but CUDA is unavailable; no fallback")
    eff_backend = _validate_backend_for_device(str(args.l_orb_backend), device)

    models = _split_items(args.models)
    for m in models:
        if m not in VALID_MODELS:
            raise ValueError(f"unsupported model {m!r}; expected one of {VALID_MODELS}")

    results = [_run_model_parity_and_overlap(m, args, device) for m in models]
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    doc: dict[str, Any] = {
        "gate": "gate108_stage2a_parity_gpu",
        "status": "PASS",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "device": str(device),
        "l_orb_backend": eff_backend,
        "l_orb_dtype": str(args.l_orb_dtype),
        "prefetch_depth": int(args.prefetch_depth),
        "results": results,
    }
    if args.out is not None:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate108_host_l_orb_probe.json", doc)
        (out_dir / "gate108_host_l_orb_probe.md").write_text(_render_parity_markdown(doc), encoding="utf-8")
    print(json.dumps(doc, indent=2), flush=True)
    return doc


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 108 Stage 2a: Pinned HostStack L_orb Parity, 10/10 Determinism, and Overlap Probe",
    )
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--case", default="4k_10fd")
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--weights", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--l-orb-backend", default="cute", choices=("cute", "triton", "torch"))
    p.add_argument("--l-orb-dtype", default="bf16", choices=("bf16", "fp32"))
    p.add_argument("--prefetch-depth", type=int, default=DEFAULT_L_ORB_PREFETCH_DEPTH)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--use-cyclic-relsym", action="store_true")
    p.add_argument("--determinism-iters", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--profile-steps", type=int, default=3)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--m-copies", type=int, default=2)
    p.add_argument("--unit-len", type=int, default=19)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.stage == "parity_gpu":
        run_stage_parity_gpu(args)
        return 0
    raise ValueError(f"unsupported stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
