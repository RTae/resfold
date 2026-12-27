"""Unit tests for Gate 108 Stage 2: Double-buffered pinned HostStack L_orb diffusion streaming."""

from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest
import torch

from benchmarks.accuracy import _gate108_host_l_orb as g108_host
from benchmarks.accuracy import gate104_symfold_whole_bench as gate104
from benchmarks.accuracy import gate105_whole_trunk_bench as gate105
from benchmarks.accuracy import gate107_virtualpair_probe as gate107
from benchmarks.accuracy import gate108_host_l_orb_probe as gate108_probe
from src.models.af3 import diffusion as af3_dm
from src.models.af3.weights import ParamScope as AF3ParamScope
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import heads as boltz2_heads
from src.models.boltz2.config import Boltz2Config
from src.runtime.host_grid import active_pinned_bytes, ring_buffers
from src.runtime.offload_events import Recorder as OffloadEventRecorder

REPO_ROOT = Path(__file__).resolve().parents[2]
CUTE_KERNEL_FILE = REPO_ROOT / "benchmarks" / "kernels" / "_gate104_offset_l_orb_cute.py"
TRITON_KERNEL_FILE = REPO_ROOT / "benchmarks" / "kernels" / "gate104_offset_l_orb_trial.py"
PROBE_FILE = REPO_ROOT / "benchmarks" / "accuracy" / "gate108_host_l_orb_probe.py"


# ------------------------------------------------------------------ Helpers


def _tiny_b2_cfg() -> Boltz2Config:
    return Boltz2Config(
        token_s=16,
        token_z=16,
        atom_s=16,
        atom_z=8,
        atom_encoder_depth=1,
        atom_decoder_depth=1,
        atom_heads=2,
        token_transformer_depth=3,
        token_transformer_heads=4,
        atoms_per_window_queries=8,
        atoms_per_window_keys=16,
    )


def _make_af3_case(
    m_copies: int,
    unit_len: int,
    *,
    use_cyclic: bool,
    seed: int,
) -> tuple[AF3ParamScope, dict[str, torch.Tensor], gate104.OrbitLayout, dict[str, torch.Tensor]]:
    cpu = torch.device("cpu")
    g = torch.Generator(device="cpu").manual_seed(seed)
    params = gate104._make_tiny_af3_diffusion_params(seed=seed)
    head = AF3ParamScope(params, af3_dm.HEAD_SCOPE)
    batch = gate104._make_tiny_af3_sym_batch(m_copies, unit_len, pad_extra=2, seed=seed)
    layout = gate104.build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_relsym=use_cyclic)
    assert layout is not None
    z_orb = torch.randn((layout.k_orb, unit_len, unit_len, 32), generator=g, dtype=torch.float32) * 0.3
    pair_dense = torch.zeros((layout.n_pad, layout.n_pad, 32), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, pair_dense, layout)
    single = torch.randn((layout.n_pad, 32), generator=g, dtype=torch.float32) * 0.3
    return head, batch, layout, {"pair": pair_dense, "single": single}


def _make_b2_case(
    m_copies: int,
    unit_len: int,
    *,
    use_cyclic: bool,
    seed: int,
) -> tuple[Any, Boltz2Config, dict[str, torch.Tensor], gate104.OrbitLayout, torch.Tensor, torch.Tensor]:
    cpu = torch.device("cpu")
    g = torch.Generator(device="cpu").manual_seed(seed)
    cfg = _tiny_b2_cfg()
    params = gate104._make_tiny_boltz2_diffusion_params(cfg, seed=seed)
    feats = gate104._make_tiny_boltz2_sym_batch(m_copies, unit_len, cfg, pad_extra=2, seed=seed)
    layout = gate104.build_orbit_layout_from_batch("boltz2", feats, device=cpu, use_cyclic_relsym=use_cyclic)
    assert layout is not None
    z_orb = torch.randn((layout.k_orb, unit_len, unit_len, cfg.token_z), generator=g, dtype=torch.float32) * 0.3
    z_dense = torch.zeros((layout.n_pad, layout.n_pad, cfg.token_z), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
    s_tr = torch.randn((1, layout.n_pad, cfg.token_s), generator=g, dtype=torch.float32) * 0.3
    return params, cfg, feats, layout, s_tr, z_dense


# ------------------------------------------------------------------ 1. AF3 & Boltz-2 Bit-Exactness, Padding & Reuse


@pytest.mark.parametrize(
    ("m_copies", "unit_len", "l_stride", "l_dtype", "use_cyclic", "prefetch_depth"),
    [
        (2, 4, 8, torch.bfloat16, True, 1),       # smallest case BF16
        (2, 4, 8, torch.float32, False, 0),       # smallest case FP32, prefetch_depth=0
        (3, 19, 32, torch.bfloat16, True, 1),     # non-32-aligned BF16
        (3, 19, 32, torch.float32, False, 2),     # non-32-aligned FP32, prefetch_depth=2
    ],
)
def test_af3_host_l_orb_bit_exact_pad_isolation_and_multistep_reuse(
    m_copies: int,
    unit_len: int,
    l_stride: int,
    l_dtype: torch.dtype,
    use_cyclic: bool,
    prefetch_depth: int,
) -> None:
    """AF3 HostStack L_orb matches GPU-resident bit-for-bit (max_abs==0.0), isolates pad NaNs, and reuses buffers."""
    torch.manual_seed(1080 + unit_len + m_copies)
    cpu = torch.device("cpu")
    head, batch, layout, emb = _make_af3_case(m_copies, unit_len, use_cyclic=use_cyclic, seed=1080 + unit_len)

    st_gpu = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=layout, l_orb_dtype=l_dtype, use_cyclic_relsym=use_cyclic,
        attention_backend="torch", token_bias_projection="triton",
        l_orb_offload="never", l_orb_stride=l_stride,
    )
    st_host = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=layout, l_orb_dtype=l_dtype, use_cyclic_relsym=use_cyclic,
        attention_backend="torch", token_bias_projection="triton",
        l_orb_offload="always", l_orb_prefetch_depth=prefetch_depth, l_orb_stride=l_stride,
    )
    assert isinstance(st_gpu.token_pair_logits, gate104.OrbitTokenLogits)
    assert isinstance(st_host.token_pair_logits, gate104.OrbitTokenLogits)
    assert st_gpu.token_pair_logits.l_orb is not None and st_gpu.token_pair_logits.host_l_orb is None
    assert st_host.token_pair_logits.l_orb is None and st_host.token_pair_logits.host_l_orb is not None
    host_l = st_host.token_pair_logits.host_l_orb
    assert not host_l.pinned  # pin=(device.type == "cuda") -> False on CPU

    try:
        # 1. Verify HostStack pad rows [unit_len:l_stride] and pad cols [unit_len:l_stride] are explicitly zeroed.
        vals = host_l.stack.values()
        assert torch.all(vals[:, :, unit_len:] == 0)
        assert torch.all(vals[:, unit_len:, :] == 0)

        # 2. Verify buffer count matches ring_buffers(write_back=False, prefetch_depth=...) and stays reused across 3 steps.
        bufs = host_l.ensure_buffers(cpu)
        assert len(bufs) == ring_buffers(write_back=False, prefetch_depth=prefetch_depth)
        buf_ptrs = [b.data_ptr() for b in bufs]

        act = torch.randn((2, layout.n_pad, 64), dtype=torch.float32) * 0.3
        sc = torch.randn((layout.n_pad, 32), dtype=torch.float32) * 0.3
        mask = batch["seq_mask"].float().expand(2, layout.n_pad)
        for step in range(3):
            step_act = act + 0.07 * step
            out_gpu = gate104.af3_diffusion_transformer_orbit(
                head.child("transformer"), step_act, mask, sc, st_gpu.token_pair_logits, attention_backend="torch",
            )
            out_host = gate104.af3_diffusion_transformer_orbit(
                head.child("transformer"), step_act, mask, sc, st_host.token_pair_logits, attention_backend="torch",
            )
            assert [b.data_ptr() for b in host_l.ensure_buffers(cpu)] == buf_ptrs
            assert float((out_host - out_gpu).abs().max().item()) == 0.0
            assert torch.equal(out_host, out_gpu)

        # 3. Poison pad rows and pad cols in HostStack with NaN; attention outputs must remain finite and bit-exact!
        vals[:, :, unit_len:] = float("nan")
        vals[:, unit_len:, :] = float("nan")
        out_gpu_ref = gate104.af3_diffusion_transformer_orbit(
            head.child("transformer"), act, mask, sc, st_gpu.token_pair_logits, attention_backend="torch",
        )
        out_host_poison = gate104.af3_diffusion_transformer_orbit(
            head.child("transformer"), act, mask, sc, st_host.token_pair_logits, attention_backend="torch",
        )
        assert bool(out_host_poison.isfinite().all().item())
        assert float((out_host_poison - out_gpu_ref).abs().max().item()) == 0.0
        assert torch.equal(out_host_poison, out_gpu_ref)
    finally:
        st_host.token_pair_logits.close()

    assert host_l.closed and host_l.buffers is None
    assert active_pinned_bytes() == 0


@pytest.mark.parametrize(
    ("m_copies", "unit_len", "l_stride", "l_dtype", "use_cyclic", "prefetch_depth"),
    [
        (2, 4, 8, torch.bfloat16, True, 1),       # smallest case BF16
        (2, 4, 8, torch.float32, False, 0),       # smallest case FP32, prefetch_depth=0
        (3, 19, 32, torch.bfloat16, True, 1),     # non-32-aligned BF16
        (3, 19, 32, torch.float32, False, 2),     # non-32-aligned FP32, prefetch_depth=2
    ],
)
def test_boltz2_host_l_orb_bit_exact_pad_isolation_and_multistep_reuse(
    m_copies: int,
    unit_len: int,
    l_stride: int,
    l_dtype: torch.dtype,
    use_cyclic: bool,
    prefetch_depth: int,
) -> None:
    """Boltz-2 HostStack L_orb matches GPU-resident bit-for-bit (max_abs==0.0), isolates pad NaNs, and reuses buffers."""
    torch.manual_seed(2080 + unit_len + m_copies)
    cpu = torch.device("cpu")
    params, cfg, feats, layout, s_tr, z_dense = _make_b2_case(
        m_copies, unit_len, use_cyclic=use_cyclic, seed=2080 + unit_len,
    )

    cond_gpu = gate104.boltz2_diffusion_conditioning_orbit(
        params, s_tr, z_dense, None, feats, layout=layout, l_orb_dtype=l_dtype,
        use_cyclic_relsym=use_cyclic, backend="torch", config=cfg,
        l_orb_offload="never", l_orb_stride=l_stride,
    )
    cond_host = gate104.boltz2_diffusion_conditioning_orbit(
        params, s_tr, z_dense, None, feats, layout=layout, l_orb_dtype=l_dtype,
        use_cyclic_relsym=use_cyclic, backend="torch", config=cfg,
        l_orb_offload="always", l_orb_prefetch_depth=prefetch_depth, l_orb_stride=l_stride,
    )
    assert cond_gpu.l_orb is not None and cond_gpu.host_l_orb is None
    assert cond_host.l_orb is None and cond_host.host_l_orb is not None
    host_l = cond_host.host_l_orb
    assert not host_l.pinned

    try:
        vals = host_l.stack.values()
        assert torch.all(vals[:, :, unit_len:] == 0)
        assert torch.all(vals[:, unit_len:, :] == 0)

        bufs = host_l.ensure_buffers(cpu)
        assert len(bufs) == ring_buffers(write_back=False, prefetch_depth=prefetch_depth)
        buf_ptrs = [b.data_ptr() for b in bufs]

        a_in = torch.randn((3, layout.n_pad, 2 * cfg.token_s), dtype=torch.float32) * 0.3
        s_in = torch.randn((3, layout.n_pad, 2 * cfg.token_s), dtype=torch.float32) * 0.3
        mask_in = feats["token_pad_mask"].repeat_interleave(3, 0).float()
        tt_scope = params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer")

        for step in range(3):
            step_a = a_in + 0.05 * step
            out_gpu = gate104.boltz2_token_transformer_orbit(tt_scope, step_a, s_in, cond_gpu, mask_in, multiplicity=3)
            out_host = gate104.boltz2_token_transformer_orbit(tt_scope, step_a, s_in, cond_host, mask_in, multiplicity=3)
            assert [b.data_ptr() for b in host_l.ensure_buffers(cpu)] == buf_ptrs
            assert float((out_host - out_gpu).abs().max().item()) == 0.0
            assert torch.equal(out_host, out_gpu)

        # Poison pad rows & cols with NaN and verify zero leakage into token_transformer outputs.
        vals[:, :, unit_len:] = float("nan")
        vals[:, unit_len:, :] = float("nan")
        out_gpu_ref = gate104.boltz2_token_transformer_orbit(tt_scope, a_in, s_in, cond_gpu, mask_in, multiplicity=3)
        out_host_poison = gate104.boltz2_token_transformer_orbit(tt_scope, a_in, s_in, cond_host, mask_in, multiplicity=3)
        assert bool(out_host_poison.isfinite().all().item())
        assert float((out_host_poison - out_gpu_ref).abs().max().item()) == 0.0
        assert torch.equal(out_host_poison, out_gpu_ref)
    finally:
        cond_host.close()

    assert host_l.closed and host_l.buffers is None
    assert active_pinned_bytes() == 0


# ------------------------------------------------------------------ 2. Policy Routing Across All 7 Concept 12 Shapes


def test_policy_routing_concept12_table33_shapes() -> None:
    """Verify auto/never/always routing across all 7 Concept 12 Table 3.3 shapes."""
    expected_map = {
        "4k_10fd": False,
        "8k_8vb4": False,
        "16k_8wht": False,
        "32k_9e7z": False,
        "24k_9k09": True,
        "16k_m2": True,
        "24k_m4": True,
    }
    assert len(gate108_probe.CONCEPT12_TABLE33_SHAPES) == 7
    seen: dict[str, bool] = {}
    for name, layers, heads, k_orb, unit_len, l_stride, dt, exp in gate108_probe.CONCEPT12_TABLE33_SHAPES:
        assert expected_map[name] is exp
        gib = g108_host.estimate_l_orb_bytes(layers, heads, k_orb, unit_len, l_stride, dt) / g108_host.GIB
        got_auto = g108_host.should_offload_l_orb(
            layers, heads, k_orb, unit_len, l_stride, dt, mode="auto", max_gib=16.0,
        )
        assert got_auto is exp, f"{name} ({gib:.2f} GiB) routed to {got_auto}, expected {exp}"
        assert g108_host.should_offload_l_orb(layers, heads, k_orb, unit_len, l_stride, dt, mode="never", max_gib=16.0) is False
        assert g108_host.should_offload_l_orb(layers, heads, k_orb, unit_len, l_stride, dt, mode="always", max_gib=16.0) is True
        seen[name] = got_auto
    assert seen == expected_map

    # Exact threshold boundary: <= max_gib stays GPU-resident, > max_gib offloads.
    exact_bytes = g108_host.estimate_l_orb_bytes(24, 16, 2, 1024, 1024, torch.bfloat16)
    exact_gib = exact_bytes / g108_host.GIB
    assert g108_host.should_offload_l_orb(24, 16, 2, 1024, 1024, torch.bfloat16, mode="auto", max_gib=exact_gib) is False
    assert g108_host.should_offload_l_orb(24, 16, 2, 1024, 1024, torch.bfloat16, mode="auto", max_gib=exact_gib - 1e-6) is True


# ------------------------------------------------------------------ 3. Lifecycle Cleanup (Normal + Mid-Run Exception + Early AF3 Close)


@pytest.mark.parametrize("model_name", ["af3", "boltz2"])
def test_runtime_context_closes_host_l_orb_on_normal_and_exception(model_name: str) -> None:
    """HostOrbitLogits closes cleanly and leaves active_pinned_bytes()==0 on both normal exit and mid-run exception."""
    if model_name == "af3":
        head, batch, layout, emb = _make_af3_case(2, 5, use_cyclic=True, seed=3081)
    else:
        params, cfg, feats, layout, s_tr, z_dense = _make_b2_case(2, 5, use_cyclic=True, seed=3082)

    # Normal exit through patch_gate104_stage1_runtime
    captured_normal = None
    with gate104.patch_gate104_stage1_runtime(
        model_name, layout=layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
        patch_pairformer=False, l_orb_offload="always", l_orb_prefetch_depth=1,
    ) as st:
        if model_name == "af3":
            static = af3_dm.diffusion_static(
                head, batch, emb, attention_backend="torch", token_bias_projection="triton", cache_dtype=torch.bfloat16,
            )
            assert isinstance(static.token_pair_logits, gate104.OrbitTokenLogits)
            captured_normal = static.token_pair_logits.host_l_orb
        else:
            cond = boltz2_dm.diffusion_conditioning(
                params, s_tr, z_dense, None, feats, mode="store", backend="torch", config=cfg,
            )
            assert isinstance(cond, gate104.OrbitDiffusionConditioning)
            captured_normal = cond.host_l_orb
        assert captured_normal is not None and not captured_normal.closed
        assert st["l_orb_offloaded"] is True
        assert st["l_orb_prefetch_depth"] == 1
        assert st["l_orb_host_gib"] >= 0.0

    assert captured_normal is not None and captured_normal.closed and captured_normal.buffers is None
    assert active_pinned_bytes() == 0

    # Exception mid-run inside runtime context
    captured_exc = None
    with pytest.raises(RuntimeError, match="mid-run boom"):
        with gate104.patch_gate104_stage1_runtime(
            model_name, layout=layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
            patch_pairformer=False, l_orb_offload="always", l_orb_prefetch_depth=1,
        ):
            if model_name == "af3":
                static = af3_dm.diffusion_static(
                    head, batch, emb, attention_backend="torch", token_bias_projection="triton", cache_dtype=torch.bfloat16,
                )
                assert isinstance(static.token_pair_logits, gate104.OrbitTokenLogits)
                captured_exc = static.token_pair_logits.host_l_orb
            else:
                cond = boltz2_dm.diffusion_conditioning(
                    params, s_tr, z_dense, None, feats, mode="store", backend="torch", config=cfg,
                )
                assert isinstance(cond, gate104.OrbitDiffusionConditioning)
                captured_exc = cond.host_l_orb
            assert captured_exc is not None and not captured_exc.closed
            raise RuntimeError("mid-run boom")

    assert captured_exc is not None and captured_exc.closed and captured_exc.buffers is None
    assert active_pinned_bytes() == 0


def test_af3_sample_diffusion_wrapper_closes_host_l_orb_before_confidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """AF3 sample_diffusion wrapper closes HostOrbitLogits immediately on exit (before confidence head runs)."""
    head, batch, layout, emb = _make_af3_case(2, 4, use_cyclic=True, seed=3085)
    created: list[g108_host.HostOrbitLogits] = []

    def _fake_sample_diffusion(p, b, e, **_kw):
        st = af3_dm.diffusion_static(
            p, b, e, attention_backend="torch", token_bias_projection="triton", cache_dtype=torch.bfloat16,
        )
        assert isinstance(st.token_pair_logits, gate104.OrbitTokenLogits)
        assert st.token_pair_logits.host_l_orb is not None
        created.append(st.token_pair_logits.host_l_orb)
        assert not st.token_pair_logits.host_l_orb.closed
        return {"ok": True}

    monkeypatch.setattr(af3_dm, "sample_diffusion", _fake_sample_diffusion)
    with gate104.patch_gate104_stage1_runtime(
        "af3", layout=layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
        patch_pairformer=False, l_orb_offload="always",
    ):
        res = af3_dm.sample_diffusion(head, batch, emb)
        assert res == {"ok": True}
        # Must already be closed while still inside the runtime context (i.e. before confidence head!).
        assert len(created) == 1 and created[0].closed and created[0].buffers is None
        assert active_pinned_bytes() == 0


def test_boltz2_early_close_before_confidence_and_g104_oom_record_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Boltz-2 cond.close() frees HostOrbitLogits before confidence starts, and Gate 104 OOM records log offload args."""
    from benchmarks.run import resfold_benchmark as bench_driver
    from benchmarks.run import resfold_e2e as e2e_driver

    params, cfg, feats, layout, s_tr, z_dense = _make_b2_case(2, 4, use_cyclic=True, seed=3086)
    confidence_saw_closed = False

    def _fake_confidence(*_a, **_kw):
        nonlocal confidence_saw_closed
        assert active_pinned_bytes() == 0
        confidence_saw_closed = True
        return {}

    with gate104.patch_gate104_stage1_runtime(
        "boltz2", layout=layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
        patch_pairformer=False, l_orb_offload="always", l_orb_prefetch_depth=1,
    ):
        cond = boltz2_dm.diffusion_conditioning(
            params, s_tr, z_dense, None, feats, mode="store", backend="torch", config=cfg,
        )
        assert isinstance(cond, gate104.OrbitDiffusionConditioning) and cond.host_l_orb is not None
        assert not cond.host_l_orb.closed
        # Mirror src/models/boltz2/model.py:451: cond.close() runs right after diffusion, before heads.confidence().
        cond.close()
        assert cond.host_l_orb.closed and cond.host_l_orb.buffers is None
        assert active_pinned_bytes() == 0
        with monkeypatch.context() as mp:
            mp.setattr(boltz2_heads, "confidence", _fake_confidence)
            boltz2_heads.confidence()
    assert confidence_saw_closed

    # Verify Gate 104 worker_l4 OOM record includes l_orb_offload_* keys matching CLI args.
    fake_batch_path = tmp_path / "batch.pkl.zst"
    fake_batch_path.write_bytes(b"")
    fake_batch = {
        "token_pad_mask": torch.ones((1, 16), dtype=torch.float32),
        "asym_id": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
        "entity_id": torch.zeros((1, 16), dtype=torch.long),
        "sym_id": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
    }
    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda _m, _w: tmp_path / "w.pt")
    monkeypatch.setattr(e2e_driver, "_load_model_params", lambda _ns, _dev, _wp: ({}, Boltz2Config()))
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda _m, _bp, _dev: (fake_batch, 16, {}))
    monkeypatch.setattr(
        gate104,
        "_run_gate104_fold_forward",
        lambda *_a, **_kw: (_ for _ in ()).throw(torch.OutOfMemoryError("CUDA out of memory")),
    )
    monkeypatch.setattr(bench_driver, "write_predicted_structures", lambda **_kw: {})
    oom_cell = tmp_path / "oom_cell"
    rc = gate104.main([
        "--stage", "worker_l4",
        "--worker-model", "boltz2",
        "--worker-arm", "stage1_symdiff_cyclic",
        "--worker-case", "8k_8vb4",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(oom_cell),
        "--device", "cpu",
        "--l-orb-offload", "always",
        "--l-orb-offload-max-gib", "12.5",
        "--l-orb-prefetch-depth", "2",
    ])
    assert rc == 0
    rec = json.loads((oom_cell / "record.json").read_text(encoding="utf-8"))
    assert rec["status"] == "oom"
    assert rec["l_orb_offload_mode"] == "always"
    assert rec["l_orb_offload_max_gib"] == 12.5
    assert rec["l_orb_prefetch_depth"] == 2


def test_build_host_orbit_logits_closes_stack_on_writer_exception() -> None:
    """An exception mid-build inside project_layer_k_band must close HostStack and leave no pinned leak."""
    calls = 0

    def _failing_proj(layer: int, k: int, r0: int, r1: int) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if layer == 1:
            raise RuntimeError("injected writer failure")
        return torch.zeros((4, r1 - r0, 8), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="injected writer failure"):
        g108_host.build_host_orbit_logits(
            num_layers=3, num_heads=4, k_orb=2, unit_len=8, l_stride=8,
            dtype=torch.bfloat16, device=torch.device("cpu"),
            project_layer_k_band=_failing_proj, prefetch_depth=1,
        )
    assert calls > 0
    assert active_pinned_bytes() == 0


# ------------------------------------------------------------------ 4. Conditioning No-Full-L_orb-Allocation Invariant


def test_conditioning_offload_never_allocates_full_l_orb_or_second_pair_copy(monkeypatch: pytest.MonkeyPatch) -> None:
    """With l_orb_offload='always' (BF16), neither AF3 nor Boltz-2 allocates full L_orb, a second full pair copy, or unbanded LN."""
    orig_zeros = torch.zeros
    orig_empty = torch.empty
    orig_ln = torch.nn.functional.layer_norm
    orig_tensor_to = torch.Tensor.to
    orig_af3_atom_enc = gate104._af3_atom_encoder_static_orbit
    orig_b2_atom_enc = gate104._boltz2_atom_encoder_orbit

    in_step4 = [False]
    step4_alloc_shapes: list[tuple[int, ...]] = []
    step4_bf16_cast_shapes: list[tuple[int, ...]] = []
    step4_ln_shapes: list[tuple[int, ...]] = []

    def _track_zeros(size, *args, **kwargs):
        if in_step4[0] and isinstance(size, tuple):
            step4_alloc_shapes.append(tuple(int(x) for x in size))
        return orig_zeros(size, *args, **kwargs)

    def _track_empty(size, *args, **kwargs):
        if in_step4[0] and isinstance(size, tuple):
            step4_alloc_shapes.append(tuple(int(x) for x in size))
        return orig_empty(size, *args, **kwargs)

    def _track_ln(inp, normalized_shape, *args, **kwargs):
        if in_step4[0]:
            step4_ln_shapes.append(tuple(int(x) for x in inp.shape))
        return orig_ln(inp, normalized_shape, *args, **kwargs)

    def _track_to(self, *args, **kwargs):
        if in_step4[0]:
            target_dt = kwargs.get("dtype")
            if target_dt is None and args and isinstance(args[0], torch.dtype):
                target_dt = args[0]
            if target_dt == torch.bfloat16 and self.dtype != torch.bfloat16:
                step4_bf16_cast_shapes.append(tuple(int(x) for x in self.shape))
        return orig_tensor_to(self, *args, **kwargs)

    def _wrap_af3_atom_enc(*args, **kwargs):
        out = orig_af3_atom_enc(*args, **kwargs)
        in_step4[0] = True
        return out

    def _wrap_b2_atom_enc(*args, **kwargs):
        out = orig_b2_atom_enc(*args, **kwargs)
        in_step4[0] = True
        return out

    # unit_len=70 > DEFAULT_L_ORB_WRITE_BAND_ROWS (64) exercises multi-band write (64 + 6 tail) & multi-band LN!
    unit_len, l_stride, band_rows = 70, 72, 32
    head, batch, af3_layout, emb = _make_af3_case(2, unit_len, use_cyclic=True, seed=4081)
    params, cfg, feats, b2_layout, s_tr, z_dense = _make_b2_case(2, unit_len, use_cyclic=True, seed=4082)

    # First compute GPU-resident references (never) before monkeypatching trackers.
    ref_af3 = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=af3_layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
        attention_backend="torch", token_bias_projection="triton", band_rows=band_rows,
        l_orb_offload="never", l_orb_stride=l_stride,
    )
    ref_b2 = gate104.boltz2_diffusion_conditioning_orbit(
        params, s_tr, z_dense, None, feats, layout=b2_layout, l_orb_dtype=torch.bfloat16,
        use_cyclic_relsym=True, backend="torch", config=cfg, band_rows=band_rows,
        l_orb_offload="never", l_orb_stride=l_stride,
    )

    monkeypatch.setattr(torch, "zeros", _track_zeros)
    monkeypatch.setattr(torch, "empty", _track_empty)
    monkeypatch.setattr(torch.nn.functional, "layer_norm", _track_ln)
    monkeypatch.setattr(torch.Tensor, "to", _track_to)
    monkeypatch.setattr(gate104, "_af3_atom_encoder_static_orbit", _wrap_af3_atom_enc)
    monkeypatch.setattr(gate104, "_boltz2_atom_encoder_orbit", _wrap_b2_atom_enc)

    # AF3 step 4 offload: ZERO full L_orb, ZERO full [K_orb, L, L, C] or [K_orb*L, L, C] pair copy or BF16 cast!
    in_step4[0] = False
    step4_alloc_shapes.clear()
    step4_bf16_cast_shapes.clear()
    step4_ln_shapes.clear()
    st_af3 = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=af3_layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
        attention_backend="torch", token_bias_projection="triton", band_rows=band_rows,
        l_orb_offload="always", l_orb_stride=l_stride,
    )
    try:
        assert in_step4[0] is True
        assert (af3_dm.NUM_BLOCKS, 16, af3_layout.k_orb, unit_len, l_stride) not in step4_alloc_shapes
        assert (af3_dm.NUM_BLOCKS, 16, af3_layout.k_orb, l_stride, l_stride) not in step4_alloc_shapes
        assert (af3_layout.k_orb, unit_len, unit_len, 32) not in step4_alloc_shapes
        assert (af3_layout.k_orb * unit_len, unit_len, 32) not in step4_alloc_shapes
        assert (af3_layout.k_orb * unit_len, unit_len, 32) not in step4_bf16_cast_shapes
        assert (af3_layout.k_orb, unit_len, unit_len, 32) not in step4_bf16_cast_shapes
        assert step4_bf16_cast_shapes and all(sh[0] <= 64 for sh in step4_bf16_cast_shapes)
        assert isinstance(ref_af3.token_pair_logits, gate104.OrbitTokenLogits)
        assert isinstance(st_af3.token_pair_logits, gate104.OrbitTokenLogits)
        assert st_af3.token_pair_logits.host_l_orb is not None
        for blk_idx, blk_view in st_af3.token_pair_logits.host_l_orb.iter_layers():
            assert torch.equal(blk_view, ref_af3.token_pair_logits.l_orb[blk_idx])
    finally:
        assert isinstance(st_af3.token_pair_logits, gate104.OrbitTokenLogits)
        st_af3.token_pair_logits.close()

    # Boltz-2 step 4 offload: ZERO full L_orb, ZERO norm_proj_orb [K_orb, L, L, C], ZERO unbanded [L, L, C] LN!
    in_step4[0] = False
    step4_alloc_shapes.clear()
    step4_bf16_cast_shapes.clear()
    step4_ln_shapes.clear()
    cond_b2 = gate104.boltz2_diffusion_conditioning_orbit(
        params, s_tr, z_dense, None, feats, layout=b2_layout, l_orb_dtype=torch.bfloat16,
        use_cyclic_relsym=True, backend="torch", config=cfg, band_rows=band_rows,
        l_orb_offload="always", l_orb_stride=l_stride,
    )
    try:
        assert in_step4[0] is True
        assert (cfg.token_transformer_depth, cfg.token_transformer_heads, b2_layout.k_orb, unit_len, l_stride) not in step4_alloc_shapes
        assert (cfg.token_transformer_depth, cfg.token_transformer_heads, b2_layout.k_orb, l_stride, l_stride) not in step4_alloc_shapes
        assert (b2_layout.k_orb, unit_len, unit_len, cfg.token_z) not in step4_alloc_shapes
        assert (unit_len, unit_len, cfg.token_z) not in step4_alloc_shapes
        assert (b2_layout.k_orb, unit_len, unit_len, cfg.token_z) not in step4_bf16_cast_shapes
        assert (unit_len, unit_len, cfg.token_z) not in step4_bf16_cast_shapes
        assert step4_bf16_cast_shapes and all(sh[0] <= 64 for sh in step4_bf16_cast_shapes)
        assert (unit_len, unit_len, cfg.token_z) not in step4_ln_shapes
        banded_ln = [sh for sh in step4_ln_shapes if len(sh) == 3 and sh[0] <= band_rows and sh[1:] == (unit_len, cfg.token_z)]
        assert len(banded_ln) >= b2_layout.k_orb * 2
        assert cond_b2.host_l_orb is not None and ref_b2.l_orb is not None
        for layer_idx, layer_view in cond_b2.host_l_orb.iter_layers():
            assert torch.equal(layer_view, ref_b2.l_orb[layer_idx])
    finally:
        cond_b2.close()


# ------------------------------------------------------------------ 5. Planted-Fault Negative Controls


def test_planted_fault_swapped_layers_and_invalid_policy_args() -> None:
    """Swapped layer indices MUST fail parity; invalid policy strings/prefetch_depth MUST raise ValueError."""
    torch.manual_seed(5081)
    head, batch, layout, emb = _make_af3_case(2, 5, use_cyclic=True, seed=5081)
    st_gpu = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=layout, l_orb_dtype=torch.float32, use_cyclic_relsym=True,
        attention_backend="torch", token_bias_projection="triton", l_orb_offload="never",
    )
    st_host = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=layout, l_orb_dtype=torch.float32, use_cyclic_relsym=True,
        attention_backend="torch", token_bias_projection="triton", l_orb_offload="always",
    )
    assert isinstance(st_gpu.token_pair_logits, gate104.OrbitTokenLogits)
    assert isinstance(st_host.token_pair_logits, gate104.OrbitTokenLogits)
    host_l = st_host.token_pair_logits.host_l_orb
    assert host_l is not None

    try:
        # Plant a deliberate fault: swap layer 0 and layer 1 slices inside HostStack.
        vals = host_l.stack.values()
        g = host_l.group
        l0 = vals[:g].clone()
        l1 = vals[g : 2 * g].clone()
        vals[:g].copy_(l1)
        vals[g : 2 * g].copy_(l0)

        act = torch.randn((2, layout.n_pad, 64), dtype=torch.float32) * 0.5
        sc = torch.randn((layout.n_pad, 32), dtype=torch.float32) * 0.5
        mask = batch["seq_mask"].float().expand(2, layout.n_pad)
        out_gpu = gate104.af3_diffusion_transformer_orbit(
            head.child("transformer"), act, mask, sc, st_gpu.token_pair_logits, attention_backend="torch",
        )
        out_bad = gate104.af3_diffusion_transformer_orbit(
            head.child("transformer"), act, mask, sc, st_host.token_pair_logits, attention_backend="torch",
        )
        assert float((out_bad - out_gpu).abs().max().item()) > 1e-4
    finally:
        st_host.token_pair_logits.close()

    # Reading from a closed HostOrbitLogits must raise RuntimeError.
    with pytest.raises(RuntimeError, match="closed"):
        next(host_l.iter_layers())

    # Invalid offload modes and prefetch depths must raise ValueError.
    for bad_mode in ("off", "true", "gpu", ""):
        with pytest.raises(ValueError, match="l_orb_offload"):
            g108_host.validate_l_orb_offload_policy(bad_mode, 16.0, 1)
    for bad_depth in (-1, -5, True):
        with pytest.raises(ValueError, match="l_orb_prefetch_depth"):
            g108_host.validate_l_orb_offload_policy("auto", 16.0, bad_depth)
    for bad_gib in (-1.0, float("nan"), float("inf"), False):
        with pytest.raises(ValueError, match="l_orb_offload_max_gib"):
            g108_host.validate_l_orb_offload_policy("auto", bad_gib, 1)

    with pytest.raises(ValueError, match="l_orb_offload"):
        with gate104.patch_gate104_stage1_runtime(
            "af3", layout=layout, l_orb_dtype=torch.bfloat16, patch_pairformer=False, l_orb_offload="bogus",
        ):
            pass
    with pytest.raises(ValueError, match="l_orb_prefetch_depth"):
        with gate105.patch_gate105_whole_trunk_runtime(
            "af3", layout=layout, l_orb_dtype=torch.bfloat16, l_orb_prefetch_depth=-2,
        ):
            pass


# ------------------------------------------------------------------ 6. Stride Contract, Overlap Summary, Gate 105/107 & Probe CLI


def test_stride_layout_and_kernel_stride_forwarding() -> None:
    """HostOrbitLogits yields [H, K_orb, unit_len, l_stride] with exact strides, honored by CuTe and Triton kernels."""
    unit_len, l_stride, h, k_orb = 19, 32, 4, 3
    holder = g108_host.build_host_orbit_logits(
        num_layers=2, num_heads=h, k_orb=k_orb, unit_len=unit_len, l_stride=l_stride,
        dtype=torch.float32, device=torch.device("cpu"),
        project_layer_k_band=lambda _l, _k, r0, r1: torch.ones((h, r1 - r0, unit_len), dtype=torch.float32),
        prefetch_depth=1,
        allocate_buffers=True,
    )
    try:
        layers = list(holder.iter_layers())
        assert len(layers) == 2
        for idx, view in layers:
            assert idx in (0, 1)
            assert tuple(view.shape) == (h, k_orb, unit_len, l_stride)
            assert tuple(view.stride()) == (k_orb * l_stride * l_stride, l_stride * l_stride, l_stride, 1)
            assert not view.is_contiguous()
    finally:
        holder.close()

    # Verify both CuTe and Triton kernels explicitly pass all 4 strides of l_orb to their GPU kernels.
    cute_src = CUTE_KERNEL_FILE.read_text(encoding="utf-8")
    triton_src = TRITON_KERNEL_FILE.read_text(encoding="utf-8")
    ast.parse(cute_src)
    ast.parse(triton_src)
    for dim in range(4):
        assert f"l_orb.stride({dim})" in cute_src
    assert "*l_orb.stride()" in triton_src


def test_summarize_l_orb_offload_events_overlap_math() -> None:
    """Verify copy-vs-compute overlap math on deterministic synthetic Recorder events."""

    class _FakeEvent:
        def __init__(self, t_ms: float) -> None:
            self.t_ms = t_ms

        def record(self, _stream=None) -> None:
            return None

        def elapsed_time(self, other: _FakeEvent) -> float:
            return other.t_ms - self.t_ms

    clock_ms = [0.0, 0.0, 10.0, 2.0, 12.0, 0.0, 2.0, 10.0, 12.0, 12.0, 20.0, 20.0, 25.0]
    idx = [0]

    def _factory(enable_timing: bool = True) -> _FakeEvent:
        del enable_timing
        ev = _FakeEvent(clock_ms[idx[0]])
        idx[0] += 1
        return ev

    rec = OffloadEventRecorder(event_factory=_factory)
    rec.phase("l_orb_diffusion")
    # Load spans [0, 10] ms; compute spans [2, 12] ms -> overlap is [2, 10] = 8 ms (80% of 10 ms load)
    l_start, l_end = rec.event(), rec.event()
    c_start, c_end = rec.event(), rec.event()
    s_start, s_end = rec.event(), rec.event()
    e_start, e_end = rec.event(), rec.event()
    # Non-slice band/slab copies in the same phase must NOT pollute slice counts or GiB totals.
    b_start, b_end = rec.event(), rec.event()
    sl_start, sl_end = rec.event(), rec.event()
    rec.copy("load", l_start, l_end, int(g108_host.GIB), item="slice")
    rec.compute("slice", c_start, c_end)
    rec.stall("read_only", "first", s_start, s_end)
    rec.stall("read_only", "inner", e_start, e_end)
    rec.copy("load", b_start, b_end, int(10 * g108_host.GIB), item="band")
    rec.copy("store", sl_start, sl_end, int(5 * g108_host.GIB), item="slab")
    rec.page_lock(0.05)

    tel = g108_host.summarize_l_orb_offload_events(rec, phase="l_orb_diffusion")
    assert tel["loads"] == 1
    assert tel["stores"] == 0
    assert tel["gib_loaded"] == pytest.approx(1.0, abs=1e-6)
    assert tel["gib_stored"] == pytest.approx(0.0, abs=1e-6)
    assert tel["load_ms"] == pytest.approx(10.0, abs=1e-4)
    assert tel["compute_ms"] == pytest.approx(10.0, abs=1e-4)
    assert tel["overlap_ms"] == pytest.approx(8.0, abs=1e-4)
    assert tel["overlap_pct"] == pytest.approx(80.0, abs=1e-2)
    assert tel["first_wait_ms"] == pytest.approx(2.0, abs=1e-4)
    assert tel["inner_wait_ms"] == pytest.approx(2.0, abs=1e-4)
    assert tel["load_wait_ms"] == pytest.approx(4.0, abs=1e-4)
    assert tel["page_lock_ms"] == pytest.approx(50.0, abs=1e-4)
    assert tel["achieved_h2d_gib_per_s"] == pytest.approx(100.0, abs=1e-2)


def test_gate105_finally_captures_s1_profile_telemetry_and_phase_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gate 105 outer finally sees profile_l_orb_offload telemetry finalized in Gate 104 __exit__, and phases reset cleanly."""

    class _FakeEvent:
        def __init__(self, t_ms: float) -> None:
            self.t_ms = t_ms

        def record(self, _stream=None) -> None:
            return None

        def elapsed_time(self, other: _FakeEvent) -> float:
            return other.t_ms - self.t_ms

    tick = [0.0]

    def _event_factory(enable_timing: bool = True) -> _FakeEvent:
        del enable_timing
        ev = _FakeEvent(tick[0])
        tick[0] += 1.0
        return ev

    created_recorders: list[OffloadEventRecorder] = []

    def _make_recorder() -> OffloadEventRecorder:
        rec = OffloadEventRecorder(event_factory=_event_factory)
        created_recorders.append(rec)
        return rec

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a, **_kw: None)
    monkeypatch.setattr(gate104, "OffloadEventRecorder", _make_recorder)

    params, cfg, feats, layout, s_tr, z_dense = _make_b2_case(2, 4, use_cyclic=True, seed=6089)
    with gate105.patch_gate105_whole_trunk_runtime(
        "boltz2", layout=layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
        l_orb_offload="always", l_orb_prefetch_depth=1, profile_l_orb_offload=True,
    ) as st105:
        cond = boltz2_dm.diffusion_conditioning(
            params, s_tr, z_dense, None, feats, mode="store", backend="torch", config=cfg,
        )
        assert created_recorders and created_recorders[0].current == "other"
        a_in = torch.zeros((2, layout.n_pad, 2 * cfg.token_s), dtype=torch.float32)
        s_in = torch.zeros((2, layout.n_pad, 2 * cfg.token_s), dtype=torch.float32)
        mask_in = feats["token_pad_mask"].repeat_interleave(2, 0).float()
        boltz2_dm.token_transformer(
            params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer"),
            a_in, s_in, cond, mask_in, multiplicity=2,
        )
        # After token_transformer exits, recorder phase must have reset away from l_orb_diffusion.
        assert created_recorders[0].current == "other"
        # Simulate a post-diffusion confidence HostGrid copy; it must land in 'other', not 'l_orb_diffusion'.
        rec = created_recorders[0]
        rec.copy("load", rec.event(), rec.event(), int(4 * g108_host.GIB), item="band")
        cond.close()

    # After context exit, Gate 105 state MUST have received finalized profile telemetry from Gate 104 __exit__!
    assert st105["l_orb_load_wait_ms"] is not None
    assert st105["l_orb_overlap_telemetry"] is not None
    assert "diffusion" in st105["l_orb_overlap_telemetry"]
    assert "static" in st105["l_orb_overlap_telemetry"]
    assert st105["l_orb_overlap_telemetry"]["diffusion"]["loads"] == 0
    assert st105["l_orb_overlap_telemetry"]["diffusion"]["gib_loaded"] == 0.0


def test_gate105_cli_plumbing_and_gate107_compatibility(tmp_path: Path) -> None:
    """Verify Gate 104/105 CLI args flow cleanly and Gate 107 virtualpair wrappers stay 100% compatible."""
    a104 = gate104.parse_args([
        "--stage", "bench_l4", "--out", str(tmp_path),
        "--l-orb-offload", "always", "--l-orb-offload-max-gib", "12.5", "--l-orb-prefetch-depth", "2",
    ])
    assert a104.l_orb_offload == "always"
    assert a104.l_orb_offload_max_gib == 12.5
    assert a104.l_orb_prefetch_depth == 2

    a105 = gate105.parse_args([
        "--stage", "bench_l4", "--out", str(tmp_path),
        "--l-orb-offload", "auto", "--l-orb-offload-max-gib", "16.0", "--l-orb-prefetch-depth", "1",
    ])
    assert a105.l_orb_offload == "auto"
    assert a105.l_orb_offload_max_gib == 16.0
    assert a105.l_orb_prefetch_depth == 1

    # Gate 105 patch_gate105_whole_trunk_runtime forwards l_orb_offload into Gate 104 and records state.
    params, cfg, feats, layout, s_tr, z_dense = _make_b2_case(2, 4, use_cyclic=True, seed=6081)
    with gate105.patch_gate105_whole_trunk_runtime(
        "boltz2", layout=layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
        l_orb_offload="always", l_orb_prefetch_depth=1,
    ) as st105:
        cond = boltz2_dm.diffusion_conditioning(
            params, s_tr, z_dense, None, feats, mode="store", backend="torch", config=cfg,
        )
        assert isinstance(cond, gate104.OrbitDiffusionConditioning)
        assert cond.host_l_orb is not None and not cond.host_l_orb.closed
    assert st105["l_orb_offloaded"] is True
    assert st105["l_orb_prefetch_depth"] == 1
    assert cond.host_l_orb.closed and active_pinned_bytes() == 0

    # Gate 107 virtualpair compatibility: forces l_orb_offload='never' and guards tok_logits.l_orb is not None.
    with gate107.patch_gate107_virtualpair_runtime("boltz2", layout=layout, mode_policy="all_k") as g107_hooks:
        cond_107 = boltz2_dm.diffusion_conditioning(
            params, s_tr, z_dense, None, feats, mode="store", backend="torch", config=cfg,
        )
        assert isinstance(cond_107, gate104.OrbitDiffusionConditioning)
        assert cond_107.l_orb is not None and cond_107.host_l_orb is None
    assert g107_hooks["l_orb_gib"] is not None and g107_hooks["l_orb_gib"] > 0.0

    # Even if af3_diffusion_static_orbit returns an offloaded OrbitTokenLogits (l_orb=None), Gate 107 wrapper must not crash.
    head, batch, af3_layout, emb = _make_af3_case(2, 4, use_cyclic=True, seed=6082)
    with gate107.patch_gate107_virtualpair_runtime("af3", layout=af3_layout, mode_policy="all_k"):
        st_off = gate104.af3_diffusion_static_orbit(
            head, batch, emb, layout=af3_layout, l_orb_dtype=torch.bfloat16, use_cyclic_relsym=True,
            attention_backend="torch", token_bias_projection="triton", l_orb_offload="always",
        )
        assert isinstance(st_off.token_pair_logits, gate104.OrbitTokenLogits)
        assert st_off.token_pair_logits.l_orb is None and st_off.token_pair_logits.host_l_orb is not None
        st_off.token_pair_logits.close()


def test_query_gpu_telemetry_zero_arg_and_probe_cpu_backend_guard() -> None:
    """Verify _query_gpu_telemetry takes 0 args (both signature & AST calls in probe) and CPU rejects GPU-only backends."""
    sig = inspect.signature(gate108_probe._query_gpu_telemetry)
    assert len(sig.parameters) == 0
    tree = ast.parse(PROBE_FILE.read_text(encoding="utf-8"))
    calls = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_query_gpu_telemetry"
    ]
    assert len(calls) >= 1
    for node in calls:
        assert len(node.args) == 0 and len(node.keywords) == 0

    with pytest.raises(RuntimeError, match="no fallback"):
        gate108_probe.main(["--stage", "parity_gpu", "--device", "cpu", "--l-orb-backend", "cute", "--synthetic"])
    if os.environ.get("TRITON_INTERPRET") != "1":
        with pytest.raises(RuntimeError, match="no fallback"):
            gate108_probe.main(["--stage", "parity_gpu", "--device", "cpu", "--l-orb-backend", "triton", "--synthetic"])


def test_gate108_host_l_orb_probe_cli_check_and_synthetic_parity(tmp_path: Path) -> None:
    """gate108_host_l_orb_probe.py --stage check exits 0 and --stage parity_gpu writes valid JSON+MD on synthetic CPU."""
    assert gate108_probe.main(["--stage", "check"]) == 0

    out_dir = tmp_path / "probe_out"
    rc = gate108_probe.main([
        "--stage", "parity_gpu",
        "--out", str(out_dir),
        "--device", "cpu",
        "--l-orb-backend", "torch",
        "--synthetic",
        "--m-copies", "2",
        "--unit-len", "5",
        "--samples", "2",
        "--determinism-iters", "3",
        "--warmup", "1",
        "--repeats", "2",
    ])
    assert rc == 0
    doc = json.loads((out_dir / "gate108_host_l_orb_probe.json").read_text(encoding="utf-8"))
    md = (out_dir / "gate108_host_l_orb_probe.md").read_text(encoding="utf-8")
    assert doc["status"] == "PASS"
    assert len(doc["results"]) == 2
    for row in doc["results"]:
        assert row["bit_deterministic"] is True
        assert row["parity"]["max_abs"] == 0.0
        assert row["parity"]["bit_exact"] is True
        assert row["active_pinned_bytes_after"] == 0
        assert isinstance(row["gpu_telemetry_samples"], list)
    assert "| `af3` |" in md and "| `boltz2` |" in md

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="no fallback"):
            gate108_probe.main(["--stage", "parity_gpu", "--device", "cuda:0", "--synthetic"])
