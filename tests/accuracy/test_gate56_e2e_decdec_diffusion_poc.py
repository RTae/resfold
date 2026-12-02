"""Unit tests for Gate 56 Real End-to-End Whole-Diffusion DecDEC PoC."""

from __future__ import annotations

import json
import weakref
from pathlib import Path

import torch

from benchmarks.accuracy import gate56_e2e_decdec_diffusion_poc as g56
from benchmarks.kernels.gate54_decdec_diff_attn import unpack_int4_1x32, unpack_u2_max_1x32
from src.models.af3 import blocks as af3_blocks
from src.models.af3 import diffusion as af3_diffusion
from src.ops import attention as attention_ops


def test_build_real_packed_diffusion_cache_compression_and_values():
    g = torch.Generator().manual_seed(5601)
    sb = [torch.randn((4, 4, 128, 128), generator=g, dtype=torch.bfloat16) * 2.0]
    seq_m = torch.arange(128) < 112

    c_i4 = g56.build_real_packed_diffusion_cache(sb, seq_m, mode="int4", device=torch.device("cpu"))
    c_u2 = g56.build_real_packed_diffusion_cache(sb, seq_m, mode="u2max_3d", device=torch.device("cpu"))

    assert len(c_i4["bases"]) == 4 and c_i4["host_res"] is None
    assert len(c_u2["bases"]) == 4 and c_u2["host_res"] is not None and len(c_u2["host_res"]) == 4
    # Exact compression: INT4 = 3.56x, u2_max = 5.33x vs BF16
    assert abs(sb[0].nbytes / c_i4["gpu_bytes"] - (16.0 / 4.5)) < 1e-2
    assert abs(sb[0].nbytes / c_u2["gpu_bytes"] - (16.0 / 3.0)) < 1e-2
    assert torch.isfinite(unpack_int4_1x32(c_i4["bases"][0])).all()
    assert torch.isfinite(unpack_u2_max_1x32(c_u2["bases"][0])).all()


def test_patch_real_decdec_diffusion_restores_all_hooks_and_routes_flash_self(monkeypatch):
    g = torch.Generator().manual_seed(5602)
    sb = [torch.randn((4, 4, 64, 64), generator=g, dtype=torch.bfloat16) * 2.0]
    seq_m = torch.ones((64,), dtype=torch.bool)
    c_u2 = g56.build_real_packed_diffusion_cache(sb, seq_m, mode="u2max_3d", device=torch.device("cpu"))

    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_dtrans = af3_diffusion.diffusion_transformer
    orig_flash = attention_ops.flash_self_attention

    calls: list[tuple[int, bool]] = []

    def fake_self_attn(layer, act, mask, pair_logits, **kwargs):
        assert pair_logits is None  # dense BF16 bias must NEVER be passed
        q = torch.randn((2, 64, 4, 48), generator=g, dtype=torch.float32) * 0.2
        k = torch.randn((2, 64, 4, 48), generator=g, dtype=torch.float32) * 0.2
        v = torch.randn((2, 64, 4, 48), generator=g, dtype=torch.float32) * 0.2
        out = attention_ops.flash_self_attention(q, k, v, mask, pair_logits, "torch", mask_mode="additive")
        assert out.shape == (2, 64, 4 * 48) and torch.isfinite(out).all()
        calls.append((layer.layer[1], True))
        return torch.zeros_like(act)

    def fake_trans(layer, act, *_args, **_kwargs):
        return torch.zeros_like(act)

    class DummyScope:
        scope = "diffuser/~/diffusion_head/transformer"

        def __init__(self, layer=(0, 0)):
            self.layer = layer

        def child(self, _name, layer=(0, 0)):
            return DummyScope(layer=layer)

    monkeypatch.setattr(af3_blocks, "self_attention", fake_self_attn)
    monkeypatch.setattr(af3_blocks, "transition_block", fake_trans)

    tel: dict = {}
    static_sentinel = af3_diffusion.DiffusionStatic(None, None, token_pair_logits=[])  # type: ignore[arg-type]
    assert static_sentinel.token_pair_logits is not None and len(static_sentinel.token_pair_logits) == 0
    with g56.patch_real_decdec_diffusion(
        arm_name="real_v2_u2max_3d_tf32",
        static_override=static_sentinel,
        packed_cache=c_u2,
        seq_mask=seq_m,
        num_samples=2,
        backend="torch",
        telemetry=tel,
    ):
        act = torch.zeros((2, 64, 4 * 48), dtype=torch.float32)
        out = af3_diffusion.diffusion_transformer(
            DummyScope(), act, seq_m.float()[None].expand(2, 64), None, None,
            num_blocks=4, super_block_size=4, num_head=4, attention_backend="torch",
        )
        assert out.shape == act.shape
        assert len(calls) == 4

    assert af3_diffusion.diffusion_static is orig_static
    assert af3_diffusion.diffusion_head is orig_head
    assert af3_diffusion.diffusion_transformer is orig_dtrans
    assert attention_ops.flash_self_attention is orig_flash


def test_gate56_cli_dry_run(tmp_path: Path):
    out_json = tmp_path / "g56_dry.json"
    rc = g56.main(["--mode", "dry-run", "--out-json", str(out_json)])
    assert rc == 0
    blob = json.loads(out_json.read_text())
    assert blob["gate"] == "gate56_e2e_decdec_diffusion_poc"
    assert blob["u2max_gpu_bytes"] < blob["int4_gpu_bytes"] < blob["dense_bytes"]


def test_make_trunk_p1_8_no_ef_arm_and_cache_release_order():
    arm = g56.make_trunk_p1_8_no_ef_arm()
    assert arm.name == "z_mxfp8_p1_8_no_ef_blk"
    assert arm.kind == "z_split"
    assert arm.z_fmt == "mxfp8_e4m3_1x32"
    assert arm.cadence == "block"
    assert arm.error_feedback is False
    assert arm.active_passes == (1, 2, 3, 4, 5, 6, 7, 8)

    events: list[str] = []

    class DummyModel:
        def sample_diffusion(self, _batch, _emb, **_kw):
            events.append("sample_diffusion")
            return {"atom_positions": torch.zeros((1, 4, 3))}

        def confidence_heads(self, _batch, _emb, _pos):
            events.append("confidence_heads")
            return {"plddt": torch.zeros((1, 4))}

        def confidence_scores(self, _batch, _conf):
            events.append("confidence_scores")
            return {"ranking_score": torch.zeros((1,))}

    class DummyCtx:
        def __enter__(self):
            events.append("enter_patch")
            return self

        def __exit__(self, *_a):
            events.append("exit_patch")
            return False

    g = torch.Generator(device="cpu").manual_seed(1)
    trunk_cache = {
        "rng_after_trunk": g.get_state(),
        "embeddings": {},
        "gathers": None,
        "distogram": torch.zeros((1,)),
    }
    out, metrics = g56.run_diffusion_then_heads_from_cache(
        DummyModel(),  # type: ignore[arg-type]
        {"seq_mask": torch.ones((4,), dtype=torch.bool)},
        trunk_cache,
        num_samples=1,
        num_steps=2,
        draws={},
        patch_ctx_factory=DummyCtx,
        release_diffusion_cache=lambda: events.append("release_cache"),
    )
    assert events == [
        "enter_patch",
        "sample_diffusion",
        "exit_patch",
        "release_cache",
        "confidence_heads",
        "confidence_scores",
    ]
    assert "diffusion_samples" in out
    assert "diff_peak_allocated_gib" in metrics and "heads_peak_allocated_gib" in metrics


def test_prepare_arm_diffusion_cache_releases_all_refs_before_heads_and_next_arm():
    g = torch.Generator().manual_seed(5609)
    dense_cpu = [torch.randn((4, 4, 64, 64), generator=g, dtype=torch.bfloat16)]
    seq_m = torch.ones((64,), dtype=torch.bool)
    static_empty = af3_diffusion.DiffusionStatic(None, None, token_pair_logits=[])  # type: ignore[arg-type]

    dead_during_heads: dict[str, bool] = {}
    prev_refs: list[weakref.ReferenceType] = []

    for arm_name in ("control_bf16_resident", "real_v2_int4_tf32", "real_v2_u2max_3d_tf32"):
        # Prior arm's cache tensors must already be garbage-collected before building the next arm.
        assert all(r() is None for r in prev_refs), f"leaked prior cache into {arm_name}"

        holder, live_mib, _pack_s, _bf16 = g56.prepare_arm_diffusion_cache(
            arm_name, dense_cpu, static_empty, seq_m, device=torch.device("cpu"),
        )
        assert live_mib > 0.0
        if arm_name == "control_bf16_resident":
            arm_refs = [weakref.ref(holder["dense_gpu"][0])]
        else:
            arm_refs = [weakref.ref(holder["packed_cache"]["bases"][0].codes)]
        prev_refs.extend(arm_refs)

        class DummyModel:
            def sample_diffusion(self, _batch, _emb, **_kw):
                assert all(r() is not None for r in arm_refs)
                return {"atom_positions": torch.zeros((1, 4, 3))}

            def confidence_heads(self, _batch, _emb, _pos):
                dead_during_heads[arm_name] = all(r() is None for r in arm_refs)
                return {"plddt": torch.zeros((1, 4))}

            def confidence_scores(self, _batch, _conf):
                return {"ranking_score": torch.zeros((1,))}

        class DummyCtx:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        trunk_cache = {
            "rng_after_trunk": torch.Generator(device="cpu").manual_seed(1).get_state(),
            "embeddings": {},
            "gathers": None,
            "distogram": torch.zeros((1,)),
        }
        g56.run_diffusion_then_heads_from_cache(
            DummyModel(),  # type: ignore[arg-type]
            {"seq_mask": torch.ones((4,), dtype=torch.bool)},
            trunk_cache,
            num_samples=1,
            num_steps=2,
            draws={},
            patch_ctx_factory=DummyCtx,
            release_diffusion_cache=holder.clear,
        )
        assert dead_during_heads[arm_name] is True
        assert all(r() is None for r in arm_refs)
