"""Tests for AF3 packed low-bit diffusion pair-logit caches (``int4``, ``u2max-3d*``)."""

from __future__ import annotations

import argparse
import importlib.util
import types

import pytest
import torch

from src.kernels.packed_bias_attention import PackedBlockBias, pack_int4_bias
from src.models.af3 import ParamScope
from src.models.af3 import diffusion as dh
from src.models.af3.modes import (
    DIFFUSION_CACHE_CHOICES,
    DIFFUSION_CACHES,
    ModeError,
    add_mode_arguments,
    mode_request,
    resolve_mode,
)
from src.models.af3.residency import residency_from_offload, run_keywords, with_decision
from src.ops import attention as attention_ops
from src.runtime.allocator import PYTORCH_DEFAULT as DEFAULT
from src.runtime.memory import close_pair
from src.runtime.packed_logits import PackedLogitCache, PackedLogitSession, PackedLogitWriter
from tests.core.models.af3.test_diffusion_bf16_cache import _bf16_pair_case, _case, _sampler_case
from tests.core.models.af3.test_diffusion_offload import float32_matmul_precision
from tests.helpers.af3_stand_ins import LINEAR, linear_model

needs_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
    reason="needs CUDA and Triton",
)


@pytest.fixture(scope="module")
def random_head(random_af3_params):
    return ParamScope(random_af3_params, dh.HEAD_SCOPE)


def _parse_mode(argv: list[str], default: str = "auto"):
    parser = argparse.ArgumentParser()
    add_mode_arguments(parser, default=default)
    parser.add_argument("--kernels", default="triton")
    args = parser.parse_args(argv)
    return mode_request(args)


# ------------------------------------------------------------------ Layer 2 ops/attention PackedBlockBias


def test_flash_self_attention_with_packed_block_bias():
    g = torch.Generator().manual_seed(42)
    b, n, h, d = 2, 32, 4, 16
    q = torch.randn((b, n, h, d), generator=g) * 0.4
    k = torch.randn((b, n, h, d), generator=g) * 0.4
    v = torch.randn((b, n, h, d), generator=g) * 0.4
    mask = torch.ones((b, n))
    mask[:, -4:] = 0.0
    bias = (torch.randn((h, n, n), generator=g) * 2.0).to(torch.bfloat16)
    packed = PackedBlockBias(pack_int4_bias(bias))

    got = attention_ops.flash_self_attention(q, k, v, mask, packed, "torch", mask_mode="additive")
    assert got.shape == (b, n, h * d) and torch.isfinite(got).all()

    with pytest.raises(ValueError, match="not both"):
        attention_ops.flash_self_attention(
            q, k, v, mask, packed, "torch", mask_mode="additive",
            bias_rows=lambda rows: bias[:, rows], query_band_rows=16,
        )
    with pytest.raises(NotImplementedError, match="additive"):
        attention_ops.flash_self_attention(q, k, v, mask, packed, "torch", mask_mode="where")


# ------------------------------------------------------------------ CPU End-to-End Sampler & Zero-Leak Tests


@pytest.mark.parametrize("packed_cache", ["int4", "u2max-3d", "u2max-3d-res", "u2max-3d-tiered"])
@pytest.mark.parametrize("batch_samples", [True, False])
@pytest.mark.parametrize("offload_whole", [False, True])
def test_sample_diffusion_packed_cache_cpu_end_to_end(random_head, packed_cache, batch_samples, offload_whole):
    batch, emb, kwargs = _sampler_case()
    kwargs.update(band_rows=16, batch_samples=batch_samples, offload_whole=offload_whole)

    want_bf16 = dh.sample_diffusion(random_head, batch, dict(emb), cache_dtype=torch.bfloat16, **kwargs)
    got = dh.sample_diffusion(random_head, batch, dict(emb), packed_cache=packed_cache, **kwargs)
    assert got["atom_positions"].shape == want_bf16["atom_positions"].shape
    assert torch.isfinite(got["atom_positions"]).all()
    # Packed cache outputs track the BF16 reference closely (not degenerate / zeroed).
    diff = (got["atom_positions"] - want_bf16["atom_positions"]).abs()
    rel = float(diff.norm().item() / want_bf16["atom_positions"].norm().clamp_min(1e-12).item())
    assert rel < 0.05


def test_u2max_3d_exercises_sparse_residuals_on_low_sigma_steps(random_head, monkeypatch):
    """Verify u2max-3d runs base-only on step 0 / high-sigma and attaches sparse residuals once sigma <= 16."""
    batch, emb = _case(torch.bfloat16)
    gen = torch.Generator().manual_seed(9)
    # 5 steps crosses sigma <= 16.0 cleanly on the last steps.
    draws = dh.SamplerDraws.draw(5, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    seen_sparse: list[bool] = []
    real_blocks = PackedLogitSession.blocks_for_step

    def spy_blocks(self, sigma, *, slot=0):
        it = real_blocks(self, sigma, slot=slot)
        blocks = list(it)
        seen_sparse.append(any(b.sparse_res is not None for b in blocks))
        return iter(blocks)

    monkeypatch.setattr(PackedLogitSession, "blocks_for_step", spy_blocks)
    out = dh.sample_diffusion(
        random_head, batch, dict(emb), num_steps=5, num_samples=2, draws=draws,
        band_rows=16, attention_backend="torch", batch_samples=True, packed_cache="u2max-3d",
    )
    assert torch.isfinite(out["atom_positions"]).all()
    assert len(seen_sparse) == 5
    assert seen_sparse[0] is False  # step 0 has no prior centroids (and high sigma)
    assert any(seen_sparse[1:])     # low-sigma steps attach 3D-contact sparse residuals


@pytest.mark.parametrize("packed_cache", ["int4", "u2max-3d", "u2max-3d-res", "u2max-3d-tiered"])
def test_sampler_and_build_always_close_packed_cache_and_session(random_head, monkeypatch, packed_cache):
    batch, emb, kwargs = _sampler_case()
    kwargs.update(band_rows=16, batch_samples=True, packed_cache=packed_cache)

    caches: list[PackedLogitCache] = []
    sessions: list[PackedLogitSession] = []
    writers: list[PackedLogitWriter] = []

    orig_cache_init = PackedLogitCache.__init__
    orig_sess_init = PackedLogitSession.__init__
    orig_writer_init = PackedLogitWriter.__init__

    def rec_cache(self, *a, **kw):
        orig_cache_init(self, *a, **kw)
        caches.append(self)

    def rec_sess(self, *a, **kw):
        orig_sess_init(self, *a, **kw)
        sessions.append(self)

    def rec_writer(self, *a, **kw):
        orig_writer_init(self, *a, **kw)
        writers.append(self)

    monkeypatch.setattr(PackedLogitCache, "__init__", rec_cache)
    monkeypatch.setattr(PackedLogitSession, "__init__", rec_sess)
    monkeypatch.setattr(PackedLogitWriter, "__init__", rec_writer)

    # 1. Normal completion closes both session and cache (zero leak into confidence heads).
    dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    assert len(caches) == 1 and caches[-1].closed
    assert len(sessions) == 1 and sessions[-1].closed

    # 2. Exception inside denoiser still closes both session and cache.
    def boom(*a, **kw):
        raise RuntimeError("injected denoiser error")

    with monkeypatch.context() as patch:
        patch.setattr(dh, "diffusion_head", boom)
        with pytest.raises(RuntimeError, match="injected denoiser error"):
            dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    assert len(caches) == 2 and caches[-1].closed
    assert len(sessions) == 2 and sessions[-1].closed

    # 3. Exception partway through _diffusion_static_in_bands closes PackedLogitWriter cleanly.
    real_proj, calls = dh.super_block_projection, []

    def fail_in_build(*a, **kw):
        calls.append(None)
        if len(calls) == 8:
            raise RuntimeError("build OOM")
        return real_proj(*a, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(dh, "super_block_projection", fail_in_build)
        with pytest.raises(RuntimeError, match="build OOM"):
            dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    assert writers[-1]._closed


# ------------------------------------------------------------------ Refusals, Modes & Residency Wiring


def test_packed_cache_refusals_in_diffusion_api(random_head):
    batch, emb, sampling = _sampler_case()
    sampling.update(band_rows=16)

    cases = [
        (dict(sampling, packed_cache="fp4"), "packed_cache must be one of"),
        (dict(sampling, packed_cache="int4", cache_pair_logits=False), "needs cache_pair_logits"),
        (dict(sampling, packed_cache="int4", host_logits=True, offload_whole=True), "host_logits"),
        (dict(sampling, packed_cache="int4", host_logits=True, offload_whole=False), "host_logits"),
        (dict(sampling, packed_cache="int4", cache_dtype=torch.bfloat16), "cache_dtype"),
        (dict(sampling, packed_cache="int4", attention_backend=None), "flash attention backend"),
        (dict(sampling, packed_cache="int4", token_bias_projection="cublas"), "token_bias_projection"),
        (dict(sampling, packed_cache="int4", cache_static=False), "cache_pair_cond and cache_static"),
        (dict(sampling, packed_cache="u2max-3d", cuda_graph=True), "cuda_graph=True"),
        (dict(sampling, packed_cache="u2max-3d-res", cuda_graph=True), "cuda_graph=True"),
        (dict(sampling, packed_cache="u2max-3d-tiered", cuda_graph=True), "cuda_graph=True"),
        (dict(sampling, packed_cache="u2max-3d", band_rows=5), "multiple of 16"),
        (dict(sampling, packed_cache="u2max-3d-tiered", band_rows=5), "multiple of 16"),
    ]
    for kw, match in cases:
        with pytest.raises(ValueError, match=match):
            dh.sample_diffusion(random_head, batch, dict(emb), **kw)

    # diffusion_static direct refusals.
    with pytest.raises(ValueError, match="host_logits"):
        dh.diffusion_static(
            random_head, batch, emb, keep_pair_cond=False, band_rows=16, attention_backend="torch",
            cache_in_bands=True, host_logits=True, packed_cache="int4",
        )
    with pytest.raises(ValueError, match="cache_pair_logits"):
        dh.diffusion_static(
            random_head, batch, emb, keep_pair_cond=False, band_rows=16, attention_backend="torch",
            cache_pair_logits=False, packed_cache="int4",
        )


def test_modes_and_residency_wiring_for_packed_caches():
    assert DIFFUSION_CACHES == {"float32": torch.float32, "bf16": torch.bfloat16}
    assert DIFFUSION_CACHE_CHOICES == (
        "float32", "bf16", "int4", "u2max-3d", "u2max-3d-res", "u2max-3d-tiered",
    )

    model = linear_model({1: LINEAR})
    for cache in ("int4", "u2max-3d", "u2max-3d-res", "u2max-3d-tiered"):
        req = _parse_mode(["--mode", "store", "--diffusion-cache", cache])
        assert req.diffusion_cache == cache
        assert req.cache_settings() == {"packed_cache": cache}
        decision = resolve_mode(
            1024, 80.0, 500.0, num_samples=1, allocator=DEFAULT, memory_model=model, requested="store",
        )
        residency = with_decision(residency_from_offload(req.offload), decision)
        band, sampling, name = run_keywords(decision, req, residency)
        assert band is None and name == cache
        assert sampling == {"cache_pair_logits": True, "offload_pair": False, "packed_cache": cache}
        assert "cache_dtype" not in sampling

        # Mode / flag conflict refusals.
        with pytest.raises(ModeError, match="auto"):
            _parse_mode(["--mode", "auto", "--diffusion-cache", cache])
        with pytest.raises(ModeError, match="recompute"):
            _parse_mode(["--mode", "recompute", "--diffusion-cache", cache])
        with pytest.raises(ModeError, match="reference"):
            _parse_mode(["--mode", "store", "--kernels", "reference", "--diffusion-cache", cache])
        with pytest.raises(ModeError, match="logits:diffusion"):
            _parse_mode([
                "--mode", "store", "--offload", "pair:diffusion+confidence,logits:diffusion",
                "--diffusion-cache", cache,
            ])

        # Residency double-check refuses logits:diffusion in residency or recompute decision.
        res_logits = residency_from_offload(
            _parse_mode(["--mode", "store", "--offload", "pair:diffusion+confidence,logits:diffusion"]).offload
        )
        with pytest.raises(ValueError, match="logits:diffusion"):
            run_keywords(decision, req, res_logits)
        recomp = resolve_mode(
            1024, 80.0, 500.0, num_samples=1, allocator=DEFAULT, memory_model=model, requested="recompute",
        )
        with pytest.raises(ValueError, match="store mode"):
            run_keywords(recomp, req, residency)

    # Existing float32 / bf16 run_keywords remain unchanged.
    req_bf = _parse_mode(["--mode", "store", "--diffusion-cache", "bf16"])
    dec_st = resolve_mode(1024, 80.0, 500.0, num_samples=1, allocator=DEFAULT, memory_model=model, requested="store")
    _, samp_bf, name_bf = run_keywords(dec_st, req_bf, residency_from_offload(req_bf.offload))
    assert name_bf == "bf16" and samp_bf == {"cache_pair_logits": True, "offload_pair": False, "cache_dtype": torch.bfloat16}
    _, samp_f32, name_f32 = run_keywords(
        dec_st, types.SimpleNamespace(diffusion_cache="float32"), residency_from_offload(req_bf.offload)
    )
    assert name_f32 == "float32" and samp_f32 == {"cache_pair_logits": True, "offload_pair": False}


# ------------------------------------------------------------------ GPU End-to-End & CUDA Graph Tests


@pytest.mark.cuda
@needs_cuda
def test_gpu_existing_presets_unchanged_and_packed_caches_end_to_end(monkeypatch):
    num_tokens = 208
    head, batch, emb, gen = _bf16_pair_case(num_tokens)
    draws = dh.SamplerDraws.draw(4, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    common = dict(
        num_steps=4, num_samples=2, draws=draws, band_rows=128,
        attention_backend="triton", batch_samples=True,
    )

    with float32_matmul_precision("high"):
        # (a) Existing store, bf16, and host_logits paths stay bit-identical to each other.
        bf16_store = dh.sample_diffusion(head, batch, dict(emb), cache_dtype=torch.bfloat16, cuda_graph=True, **common)
        hosted_emb = dict(emb)
        bf16_host = dh.sample_diffusion(
            head, batch, hosted_emb, cache_dtype=torch.bfloat16, offload_whole=True, host_logits=True,
            cuda_graph=True, **common,
        )
        close_pair(hosted_emb)
        assert torch.equal(bf16_host["atom_positions"], bf16_store["atom_positions"])

        # Track cache & session closure across packed runs.
        caches: list[PackedLogitCache] = []
        sessions: list[PackedLogitSession] = []
        orig_c, orig_s = PackedLogitCache.__init__, PackedLogitSession.__init__

        def spy_c(self, *a, **kw):
            orig_c(self, *a, **kw)
            caches.append(self)

        def spy_s(self, *a, **kw):
            orig_s(self, *a, **kw)
            sessions.append(self)

        monkeypatch.setattr(PackedLogitCache, "__init__", spy_c)
        monkeypatch.setattr(PackedLogitSession, "__init__", spy_s)

        # (b) packed_cache="int4" runs both eager and cuda_graph=True with identical bits.
        int4_eager = dh.sample_diffusion(head, batch, dict(emb), packed_cache="int4", cuda_graph=False, **common)
        int4_graph = dh.sample_diffusion(head, batch, dict(emb), packed_cache="int4", cuda_graph=True, **common)
        assert torch.isfinite(int4_eager["atom_positions"]).all()
        assert torch.equal(int4_graph["atom_positions"], int4_eager["atom_positions"])

        # (c) packed_cache="u2max-3d" runs clean end-to-end with offload_whole=True and zero leak.
        u2_emb = dict(emb)
        u2_out = dh.sample_diffusion(
            head, batch, u2_emb, packed_cache="u2max-3d", offload_whole=True, cuda_graph=False, **common,
        )
        close_pair(u2_emb)
        assert torch.isfinite(u2_out["atom_positions"]).all()

    assert len(caches) == 3 and all(c.closed for c in caches)
    assert len(sessions) == 3 and all(s.closed for s in sessions)
