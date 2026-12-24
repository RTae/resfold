"""Unit tests for Gate 104: Stage 0 Profiler, Stage 1A L_orb FlashAttention, and Stage 1B Factored Diffusion."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import inspect
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate104_symfold_whole_bench as gate104
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs
from benchmarks.kernels import gate104_offset_l_orb_trial as trial1a
from src.kernels import constants
from src.models.af3 import diffusion as af3_dm
from src.models.af3 import evoformer as af3_evo
from src.models.af3 import features as af3_features
from src.models.af3 import heads as af3_heads
from src.models.af3 import model as af3_model_mod
from src.models.af3.weights import ParamScope as AF3ParamScope
from src.models.boltz2 import atom_attention as boltz2_atom_attn
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import embedders as boltz2_embedders
from src.models.boltz2 import heads as boltz2_heads
from src.models.boltz2 import model as boltz2_model
from src.models.boltz2 import trunk as boltz2_trunk
from src.models.boltz2.config import Boltz2Config
from src.runtime.host_grid import HostGrid
from src.stacks import gpu as trunk_gpu
from src.stacks import host as trunk_host

REPO_ROOT = Path(__file__).resolve().parents[2]
JOB_SCRIPT = REPO_ROOT / "benchmarks" / "cluster" / "gate104_symfold_whole_job.sh"
CUTE_KERNEL_FILE = REPO_ROOT / "benchmarks" / "kernels" / "_gate104_offset_l_orb_cute.py"


# ------------------------------------------------------------------ Helpers


def _dense_padded_attention_ref(
    q_5d: torch.Tensor,  # [B, H, M, L, D]
    k_5d: torch.Tensor,  # [B, H, M, L, D]
    v_5d: torch.Tensor,  # [B, H, M, L, D]
    l_orb: torch.Tensor,  # [H, K_orb, L, L_stride]
    lut: torch.Tensor,  # [M, M]
    unit_idx: torch.Tensor,  # [M, L]
    n_pad: int,
    *,
    key_mask_5d: torch.Tensor | None,  # [B, M, L]
    scale: float,
    mask_value: float,
) -> torch.Tensor:
    """Reference dense FP32 attention on full ``[B, H, N_pad, N_pad]`` with trailing padded tokens masked."""
    b, h, m, unit_len, d = q_5d.shape
    u_flat = unit_idx.reshape(-1)
    q_pad = torch.randn((b, h, n_pad, d), dtype=torch.float32) * 0.2
    k_pad = torch.randn((b, h, n_pad, d), dtype=torch.float32) * 0.2
    v_pad = torch.randn((b, h, n_pad, d), dtype=torch.float32) * 0.2
    q_pad[:, :, u_flat, :] = q_5d.reshape(b, h, m * unit_len, d)
    k_pad[:, :, u_flat, :] = k_5d.reshape(b, h, m * unit_len, d)
    v_pad[:, :, u_flat, :] = v_5d.reshape(b, h, m * unit_len, d)

    bias_pad = torch.randn((h, n_pad, n_pad), dtype=torch.float32) * 0.3
    for u in range(m):
        for v in range(m):
            k_sl = int(lut[u, v].item())
            bias_pad[:, unit_idx[u][:, None], unit_idx[v][None, :]] = l_orb[:, k_sl, :, :unit_len]

    km_pad = torch.zeros((b, n_pad), dtype=torch.bool)
    if key_mask_5d is None:
        km_pad[:, u_flat] = True
    else:
        km_pad[:, u_flat] = key_mask_5d.reshape(b, m * unit_len)

    scores = torch.einsum("bhqd,bhkd->bhqk", q_pad, k_pad) * scale + bias_pad.unsqueeze(0)
    scores = scores - (1.0 - km_pad.float())[:, None, None, :] * mask_value
    probs = torch.softmax(scores, dim=-1)
    out_pad = torch.einsum("bhqk,bhkd->bhqd", probs, v_pad)
    return out_pad[:, :, u_flat, :].reshape(b, h, m, unit_len, d)


def _make_chain_ids(entity_specs: list[tuple[int, int, int]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(asym_id, entity_id, sym_id)`` from ``[(entity_id, num_copies, length), ...]``."""
    asym_list: list[int] = []
    ent_list: list[int] = []
    sym_list: list[int] = []
    cid = 0
    for eid, count, length in entity_specs:
        for copy_i in range(count):
            asym_list.extend([cid] * length)
            ent_list.extend([eid] * length)
            sym_list.extend([copy_i + 1] * length)
            cid += 1
    return (
        torch.tensor(asym_list, dtype=torch.long),
        torch.tensor(ent_list, dtype=torch.long),
        torch.tensor(sym_list, dtype=torch.long),
    )


# ------------------------------------------------------------------ 1. Stage 1A: offset_l_orb_attention_ref & Mutant Checks


@pytest.mark.parametrize(
    ("tag", "m", "k_orb", "group", "unit_len", "bsz", "mask_value"),
    [
        ("m2_k2_B1_af3", 2, 2, "cyclic", 9, 1, trial1a.AF3_MASK_VALUE),
        ("m2_k3_B5_b2", 2, 3, "m2_exact", 11, 5, trial1a.BOLTZ2_MASK_VALUE),
        ("m5_odd_B1_af3", 5, 5, "cyclic", 7, 1, trial1a.AF3_MASK_VALUE),
        ("m5_odd_B5_b2", 5, 5, "cyclic", 7, 5, trial1a.BOLTZ2_MASK_VALUE),
        ("d2_k4_B1_af3", 4, 4, "d2", 6, 1, trial1a.AF3_MASK_VALUE),
        ("d2_k4_B5_b2", 4, 4, "d2", 6, 5, trial1a.BOLTZ2_MASK_VALUE),
    ],
)
def test_offset_l_orb_attention_ref_exact_dense_match_with_trailing_pad(
    tag: str,
    m: int,
    k_orb: int,
    group: str,
    unit_len: int,
    bsz: int,
    mask_value: float,
) -> None:
    """Verify exact FP32 match (< 1e-5) vs full dense padded attention across M=2(K=2,3), M=5, D_2, B=1/5."""
    torch.manual_seed(1040 + m * 17 + k_orb * 5 + bsz)
    h, d = 4, 48
    n_val = m * unit_len
    n_pad = n_val + 5  # trailing padded tokens beyond M*L
    # Non-contiguous interleaved permutation of valid slots inside 0..n_pad-1 to verify arbitrary bijection.
    perm = torch.randperm(n_val)
    unit_idx = perm.view(m, unit_len)

    if group == "m2_exact":
        lut = torch.tensor([[0, 1], [2, 0]], dtype=torch.int32)
    elif group == "d2":
        u_g = torch.arange(4, dtype=torch.int32)[:, None]
        v_g = torch.arange(4, dtype=torch.int32)[None, :]
        lut = torch.bitwise_xor(u_g, v_g).to(torch.int32)
    else:
        u_g = torch.arange(m, dtype=torch.int32)[:, None]
        v_g = torch.arange(m, dtype=torch.int32)[None, :]
        lut = ((v_g - u_g) % m).to(torch.int32)

    q = torch.randn((bsz, h, m, unit_len, d), dtype=torch.float32) * 0.4
    k = torch.randn((bsz, h, m, unit_len, d), dtype=torch.float32) * 0.4
    v = torch.randn((bsz, h, m, unit_len, d), dtype=torch.float32) * 0.4
    l_orb = trial1a.pad_l_orb_stride(torch.randn((h, k_orb, unit_len, unit_len), dtype=torch.float32) * 0.5, align=8)
    km = torch.ones((bsz, m, unit_len), dtype=torch.bool)
    km[:, -1, -2:] = False  # internal masked keys inside last copy
    scale = float(d) ** -0.5

    ref_dense = _dense_padded_attention_ref(
        q, k, v, l_orb, lut, unit_idx, n_pad, key_mask_5d=km, scale=scale, mask_value=mask_value,
    )
    got_vec = trial1a.offset_l_orb_attention_ref(
        q, k, v, l_orb, lut, key_mask=km, scale=scale, mask_value=mask_value, force_chunked=False,
    )
    got_chk = trial1a.offset_l_orb_attention_ref(
        q, k, v, l_orb, lut, key_mask=km, scale=scale, mask_value=mask_value, force_chunked=True,
    )
    diff_vec = float((got_vec - ref_dense).abs().max().item())
    diff_chk = float((got_chk - ref_dense).abs().max().item())
    assert diff_vec < 1e-5, f"{tag} vectorized ref exceeded 1e-5: {diff_vec}"
    assert diff_chk < 1e-5, f"{tag} chunked ref exceeded 1e-5: {diff_chk}"


def test_offset_l_orb_mutant_swapped_lut_and_swapped_head_fail() -> None:
    """Mutant check: corrupting ORBIT_LUT or swapping heads MUST diverge sharply (> 1e-2)."""
    torch.manual_seed(1042)
    b, h, m, k_orb, unit_len, d = 2, 4, 2, 3, 11, 48
    q = torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.5
    k = torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.5
    v = torch.randn((b, h, m, unit_len, d), dtype=torch.float32) * 0.5
    l_orb = torch.randn((h, k_orb, unit_len, unit_len), dtype=torch.float32) * 1.2
    lut_ok = torch.tensor([[0, 1], [2, 0]], dtype=torch.int32)
    ref = trial1a.offset_l_orb_attention_ref(q, k, v, l_orb, lut_ok)

    lut_swapped = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    out_bad_lut = trial1a.offset_l_orb_attention_ref(q, k, v, l_orb, lut_swapped)
    out_bad_head = trial1a.offset_l_orb_attention_ref(q, k, v, l_orb.flip(0), lut_ok)

    assert float((out_bad_lut - ref).abs().max().item()) > 1e-2
    assert float((out_bad_head - ref).abs().max().item()) > 1e-2


def test_offset_l_orb_triton_no_silent_fallback_and_rtx4090_smem_budget() -> None:
    """Verify Triton backend fails clearly without CUDA/Triton (no fallback) and honors 101,376 B SMEM cap."""
    smem_f32 = trial1a.estimate_offset_l_orb_smem_bytes(48, torch.float32, torch.float32, block_q=64, block_k=64, num_stages=1)
    smem_b16 = trial1a.estimate_offset_l_orb_smem_bytes(48, torch.float32, torch.bfloat16, block_q=64, block_k=64, num_stages=1)
    assert smem_f32 == 65536 <= constants.RTX_4090_SHARED_MEMORY
    assert smem_b16 == 57344 <= constants.RTX_4090_SHARED_MEMORY
    # Oversize FP32 tile (128x128, s=1 -> > 101,376 B) must be flagged above limit
    assert trial1a.estimate_offset_l_orb_smem_bytes(48, torch.float32, torch.float32, block_q=128, block_k=128, num_stages=1) > constants.RTX_4090_SHARED_MEMORY

    q = torch.randn((1, 2, 2, 8, 48), dtype=torch.float32)
    l_orb = torch.randn((2, 2, 8, 8), dtype=torch.float32)
    lut = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    # backend='torch' works on CPU
    out_torch = trial1a.offset_l_orb_flash_attention(q, q, q, l_orb, lut, backend="torch")
    assert out_torch.shape == q.shape
    # backend='triton' on CPU without TRITON_INTERPRET=1 MUST raise RuntimeError (no silent fallback)
    if os.environ.get("TRITON_INTERPRET") != "1":
        with pytest.raises(RuntimeError, match="no fallback"):
            trial1a.offset_l_orb_flash_attention(q, q, q, l_orb, lut, backend="triton")

    # Input validation: mismatched dtypes and zero-sized axes must raise ValueError
    with pytest.raises(ValueError, match="dtypes must match"):
        trial1a.offset_l_orb_attention_ref(q, q.bfloat16(), q, l_orb, lut)
    with pytest.raises(ValueError, match="positive"):
        trial1a.offset_l_orb_attention_ref(
            torch.empty((1, 2, 0, 8, 48)),
            torch.empty((1, 2, 0, 8, 48)),
            torch.empty((1, 2, 0, 8, 48)),
            l_orb,
            torch.empty((0, 0), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="positive"):
        trial1a.offset_l_orb_attention_ref(
            torch.empty((1, 2, 2, 0, 48)),
            torch.empty((1, 2, 2, 0, 48)),
            torch.empty((1, 2, 2, 0, 48)),
            torch.empty((2, 2, 0, 0)),
            lut,
        )


# ------------------------------------------------------------------ 2. Stage 1B: AF3 & Boltz-2 Factored Diffusion Exactness


@pytest.mark.parametrize(
    ("m_copies", "unit_len", "use_cyclic", "expected_group", "expected_k_orb"),
    [
        (2, 5, False, "toeplitz_exact", 3),
        (2, 5, True, "cyclic", 2),
        (3, 5, False, "toeplitz_exact", 5),
        (3, 5, True, "cyclic", 3),
    ],
)
def test_af3_factored_diffusion_conditioning_and_transformer_exactness(
    m_copies: int,
    unit_len: int,
    use_cyclic: bool,
    expected_group: str,
    expected_k_orb: int,
) -> None:
    """Verify AF3 Z_orb -> pair_cond_orb -> atom_z_orb -> L_orb + transformer exact match (< 1e-4 FP32)."""
    torch.manual_seed(1043 + m_copies)
    cpu = torch.device("cpu")
    params = gate104._make_tiny_af3_diffusion_params(seed=1043)
    head = AF3ParamScope(params, af3_dm.HEAD_SCOPE)
    batch = gate104._make_tiny_af3_sym_batch(m_copies, unit_len, pad_extra=3, seed=1043 + m_copies)
    layout = gate104.build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_relsym=use_cyclic)
    assert layout is not None
    assert layout.group_type == expected_group
    assert layout.k_orb == expected_k_orb
    if not use_cyclic and m_copies == 3:
        # Confirm exact Toeplitz reverse-adjacent pair (u=1, v=0) != forward-adjacent pair (u=0, v=1)
        assert int(layout.orbit_lut[1, 0].item()) != int(layout.orbit_lut[0, 1].item())
        assert int(layout.orbit_lut[1, 0].item()) == int(layout.orbit_lut[2, 1].item())

    n_val = m_copies * unit_len
    n_pad = layout.n_pad
    z_orb_init = torch.randn((layout.k_orb, unit_len, unit_len, 32), dtype=torch.float32) * 0.3
    pair_dense = torch.zeros((n_pad, n_pad, 32), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb_init, pair_dense, layout)
    single = torch.randn((n_pad, 32), dtype=torch.float32) * 0.3
    emb = {"pair": pair_dense, "single": single}

    rel_ctx = _patched_attrs(gate104._cyclic_relsym_patches_g104("af3", layout)) if use_cyclic else contextlib.nullcontext()
    with rel_ctx:
        ref_static = af3_dm.diffusion_static(
            head, batch, emb, attention_backend=None, token_bias_projection="cublas", cache_dtype=torch.float32,
        )
        act_1 = torch.randn((n_pad, 64), dtype=torch.float32) * 0.3
        act_b = torch.randn((2, n_pad, 64), dtype=torch.float32) * 0.3
        sc = torch.randn((n_pad, 32), dtype=torch.float32) * 0.3
        mask_1 = batch["seq_mask"].float()
        mask_b = mask_1.expand(2, n_pad)
        ref_tr_1 = af3_dm.diffusion_transformer(
            head.child("transformer"), act_1, mask_1, sc, None,
            pair_logits=ref_static.token_pair_logits, attention_backend=None,
        )
        ref_tr_b = af3_dm.diffusion_transformer(
            head.child("transformer"), act_b, mask_b, sc, None,
            pair_logits=ref_static.token_pair_logits, attention_backend=None,
        )

    # Test with BOTH dense Tensor pair AND HostGrid trunk pair (mirroring offload_whole=True!).
    with HostGrid(n_pad, 32, torch.float32, pin=False) as hgrid:
        hgrid.copy_from_dense(pair_dense)
        emb_host = {"pair": hgrid, "single": single}
        with gate104.patch_gate104_stage1_runtime(
            "af3", layout=layout, l_orb_dtype=torch.float32, use_cyclic_relsym=use_cyclic, patch_pairformer=False,
        ) as st:
            got_static = af3_dm.diffusion_static(
                head, batch, emb_host, attention_backend=None, token_bias_projection="cublas", cache_dtype=torch.float32,
            )
            got_tr_1 = af3_dm.diffusion_transformer(
                head.child("transformer"), act_1, mask_1, sc, None,
                pair_logits=got_static.token_pair_logits, attention_backend=None,
            )
            got_tr_b = af3_dm.diffusion_transformer(
                head.child("transformer"), act_b, mask_b, sc, None,
                pair_logits=got_static.token_pair_logits, attention_backend=None,
            )

    assert st["diffusion_static_calls"] == 1
    assert st["diffusion_token_attn_calls"] == 2
    assert isinstance(got_static.token_pair_logits, gate104.OrbitTokenLogits)
    assert float((got_static.atoms.pair_cond - ref_static.atoms.pair_cond).abs().max().item()) < 1e-4
    assert float((got_static.atoms.encoder_pair_logits - ref_static.atoms.encoder_pair_logits).abs().max().item()) < 1e-4
    assert float((got_static.atoms.decoder_pair_logits - ref_static.atoms.decoder_pair_logits).abs().max().item()) < 1e-4

    # Verify L_orb matches every dense super-block logit on all valid pairs (u, v)
    l_orb = got_static.token_pair_logits.l_orb
    lut = layout.orbit_lut.long()
    u_idx = layout.unit_idx
    for sb in range(af3_dm.NUM_BLOCKS // af3_dm.SUPER_BLOCK_SIZE):
        for blk in range(af3_dm.SUPER_BLOCK_SIZE):
            dense_blk = ref_static.token_pair_logits[sb][blk]  # [H, N_pad, N_pad]
            orb_blk = l_orb[sb * af3_dm.SUPER_BLOCK_SIZE + blk, :, :, :, :unit_len]  # [H, K_orb, L, L]
            for u in range(m_copies):
                for v in range(m_copies):
                    want = dense_blk[:, u_idx[u][:, None], u_idx[v][None, :]]
                    got = orb_blk[:, int(lut[u, v].item())]
                    assert float((got - want).abs().max().item()) < 1e-4

    assert float((got_tr_1[:n_val] - ref_tr_1[:n_val]).abs().max().item()) < 1e-4
    assert float((got_tr_b[:, :n_val] - ref_tr_b[:, :n_val]).abs().max().item()) < 1e-4


@pytest.mark.parametrize(
    ("m_copies", "unit_len", "use_cyclic", "compact"),
    [
        (2, 5, False, True),
        (2, 5, False, False),
        (3, 5, False, True),
        (3, 5, True, True),
    ],
)
def test_boltz2_factored_diffusion_conditioning_and_transformer_exactness(
    m_copies: int,
    unit_len: int,
    use_cyclic: bool,
    compact: bool,
) -> None:
    """Verify Boltz-2 Z_orb -> pair_cond_orb -> atom_z_orb -> L_orb + token_transformer exact match (< 1e-4 FP32)."""
    torch.manual_seed(1044 + m_copies)
    cpu = torch.device("cpu")
    cfg = Boltz2Config(
        token_s=16, token_z=16, atom_s=16, atom_z=8,
        atom_encoder_depth=1, atom_decoder_depth=1, atom_heads=2,
        token_transformer_depth=2, token_transformer_heads=4,
        atoms_per_window_queries=8, atoms_per_window_keys=16,
    )
    params = gate104._make_tiny_boltz2_diffusion_params(cfg, seed=1044)
    feats = gate104._make_tiny_boltz2_sym_batch(m_copies, unit_len, cfg, pad_extra=3, compact=compact, seed=1044 + m_copies)
    layout = gate104.build_orbit_layout_from_batch("boltz2", feats, device=cpu, use_cyclic_relsym=use_cyclic)
    assert layout is not None
    if not use_cyclic:
        assert layout.group_type == "toeplitz_exact" and layout.k_orb == 2 * m_copies - 1
    else:
        assert layout.group_type == "cyclic" and layout.k_orb == m_copies

    n_val = m_copies * unit_len
    n_pad = layout.n_pad
    z_orb_init = torch.randn((layout.k_orb, unit_len, unit_len, cfg.token_z), dtype=torch.float32) * 0.3
    z_dense = torch.zeros((n_pad, n_pad, cfg.token_z), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb_init, z_dense, layout)
    s_tr = torch.randn((1, n_pad, cfg.token_s), dtype=torch.float32) * 0.3

    rel_ctx = _patched_attrs(gate104._cyclic_relsym_patches_g104("boltz2", layout)) if use_cyclic else contextlib.nullcontext()
    with rel_ctx:
        rel_dense = boltz2_embedders.relative_position_encoding(params.scope("rel_pos"), feats)
        ref_cond = boltz2_dm.diffusion_conditioning(
            params, s_tr, z_dense[None], rel_dense, feats, mode="store", backend="torch", config=cfg,
        )
        a_in = torch.randn((3, n_pad, 2 * cfg.token_s), dtype=torch.float32) * 0.3
        s_in = torch.randn((3, n_pad, 2 * cfg.token_s), dtype=torch.float32) * 0.3
        mask_in = feats["token_pad_mask"].repeat_interleave(3, 0).float()
        ref_tr = boltz2_dm.token_transformer(
            params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer"),
            a_in, s_in, ref_cond, mask_in, multiplicity=3,
        )

    # Pass trunk pair via HostGrid (mirroring Boltz-2 8k pair:trunk+diffusion+confidence offload!).
    with HostGrid(n_pad, cfg.token_z, torch.float32, pin=False) as hgrid:
        hgrid.copy_from_dense(z_dense)
        with gate104.patch_gate104_stage1_runtime(
            "boltz2", layout=layout, l_orb_dtype=torch.float32, use_cyclic_relsym=use_cyclic, patch_pairformer=False,
        ) as st:
            got_cond = boltz2_dm.diffusion_conditioning(
                params, s_tr, hgrid, None, feats, mode="recompute", backend="torch", config=cfg,
            )
            got_tr = boltz2_dm.token_transformer(
                params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer"),
                a_in, s_in, got_cond, mask_in, multiplicity=3,
            )

    assert st["diffusion_static_calls"] == 1
    assert st["diffusion_token_attn_calls"] == 1
    assert isinstance(got_cond, gate104.OrbitDiffusionConditioning)
    assert got_cond.pair_norm is None, "Stage 1B must drop dense pair_norm (32.5 GiB on 8k)"
    assert got_cond.l_orb is not None
    assert float((got_cond.q - ref_cond.q).abs().max().item()) < 1e-4
    assert float((got_cond.c - ref_cond.c).abs().max().item()) < 1e-4
    assert float((got_cond.atom_enc_bias - ref_cond.atom_enc_bias).abs().max().item()) < 1e-4
    assert float((got_cond.atom_dec_bias - ref_cond.atom_dec_bias).abs().max().item()) < 1e-4

    # Verify L_orb matches ref_cond.layer_bias(layer) on every valid (u, v) block
    lut = layout.orbit_lut.long()
    u_idx = layout.unit_idx
    for layer in range(cfg.token_transformer_depth):
        dense_lb = ref_cond.layer_bias(layer)[0].permute(2, 0, 1)  # [H, N_pad, N_pad]
        orb_lb = got_cond.l_orb[layer, :, :, :, :unit_len]  # [H, K_orb, L, L]
        for u in range(m_copies):
            for v in range(m_copies):
                want = dense_lb[:, u_idx[u][:, None], u_idx[v][None, :]]
                got = orb_lb[:, int(lut[u, v].item())]
                assert float((got - want).abs().max().item()) < 1e-4

    assert float((got_tr[:, :n_val] - ref_tr[:, :n_val]).abs().max().item()) < 1e-4


def test_af3_and_boltz2_bf16_l_orb_dtype_path() -> None:
    """Verify BF16 L_orb projection path produces BF16 L_orb matching FP32 ref within BF16 tolerance."""
    torch.manual_seed(1049)
    cpu = torch.device("cpu")

    # AF3 BF16 L_orb (default per Decision 94a/95a)
    af3_params = gate104._make_tiny_af3_diffusion_params(seed=1049)
    head = AF3ParamScope(af3_params, af3_dm.HEAD_SCOPE)
    batch = gate104._make_tiny_af3_sym_batch(2, 5, pad_extra=2, seed=1049)
    layout = gate104.build_orbit_layout_from_batch("af3", batch, device=cpu, use_cyclic_m2=False)
    assert layout is not None
    pair_dense = torch.zeros((layout.n_pad, layout.n_pad, 32), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(torch.randn((3, 5, 5, 32)) * 0.3, pair_dense, layout)
    emb = {"pair": pair_dense, "single": torch.randn((layout.n_pad, 32)) * 0.3}
    st_f32 = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=layout, l_orb_dtype=torch.float32, attention_backend="torch", token_bias_projection="triton",
    )
    st_b16 = gate104.af3_diffusion_static_orbit(
        head, batch, emb, layout=layout, l_orb_dtype=torch.bfloat16, attention_backend="torch", token_bias_projection="triton",
    )
    assert isinstance(st_f32.token_pair_logits, gate104.OrbitTokenLogits)
    assert isinstance(st_b16.token_pair_logits, gate104.OrbitTokenLogits)
    assert st_b16.token_pair_logits.l_orb.dtype == torch.bfloat16
    assert float((st_b16.token_pair_logits.l_orb.float() - st_f32.token_pair_logits.l_orb).abs().max().item()) < 5e-2

    # Boltz-2 BF16 L_orb optional toggle
    cfg = Boltz2Config(
        token_s=16, token_z=16, atom_s=16, atom_z=8,
        atom_encoder_depth=1, atom_decoder_depth=1, atom_heads=2,
        token_transformer_depth=2, token_transformer_heads=4,
        atoms_per_window_queries=8, atoms_per_window_keys=16,
    )
    b2_params = gate104._make_tiny_boltz2_diffusion_params(cfg, seed=1049)
    feats = gate104._make_tiny_boltz2_sym_batch(2, 5, cfg, pad_extra=2, compact=True, seed=1049)
    b2_lay = gate104.build_orbit_layout_from_batch("boltz2", feats, device=cpu, use_cyclic_m2=False)
    assert b2_lay is not None
    z_dense = torch.zeros((b2_lay.n_pad, b2_lay.n_pad, cfg.token_z), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(torch.randn((3, 5, 5, cfg.token_z)) * 0.3, z_dense, b2_lay)
    s_tr = torch.randn((1, b2_lay.n_pad, cfg.token_s)) * 0.3
    c_f32 = gate104.boltz2_diffusion_conditioning_orbit(
        b2_params, s_tr, z_dense, None, feats, layout=b2_lay, l_orb_dtype=torch.float32, backend="torch", config=cfg,
    )
    c_b16 = gate104.boltz2_diffusion_conditioning_orbit(
        b2_params, s_tr, z_dense, None, feats, layout=b2_lay, l_orb_dtype=torch.bfloat16, backend="torch", config=cfg,
    )
    assert c_f32.l_orb is not None and c_b16.l_orb is not None
    assert c_f32.l_orb.dtype == torch.float32 and c_b16.l_orb.dtype == torch.bfloat16
    assert float((c_b16.l_orb.float() - c_f32.l_orb).abs().max().item()) < 5e-2


# ------------------------------------------------------------------ 3. GCD Mixed-Stoichiometry Detector & Group LUTs


def test_gcd_mixed_stoichiometry_detector_and_fallback_cases() -> None:
    """Verify M_gcd detector on A_4, A_12 B_12, A_4 B_2 -> M=2, A_4 B_1 -> M=1, A_1 -> M=1, and unequal lens."""
    cpu = torch.device("cpu")

    # A_4 -> M = 4 (supports both cyclic and D_2)
    a4_a, a4_e, a4_s = _make_chain_ids([(0, 4, 6)])
    st_a4 = gate104.detect_stoichiometry_gcd(a4_a, a4_e, a4_s)
    assert st_a4["m_gcd"] == 4 and st_a4["eligible_m_ge_2"] is True
    lay_d2 = gate104.build_orbit_layout(a4_a, a4_e, a4_s, torch.arange(len(a4_a)), len(a4_a), device=cpu, group_type="d2")
    assert lay_d2 is not None and lay_d2.group_type == "d2" and lay_d2.k_orb == 4
    assert torch.equal(lay_d2.orbit_lut, torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]], dtype=torch.int32))

    # A_12 B_12 -> M = 12 (cyclic -> K=12; unwrapped toeplitz -> K=23)
    a12b12_a, a12b12_e, a12b12_s = _make_chain_ids([(0, 12, 4), (1, 12, 3)])
    st_12 = gate104.detect_stoichiometry_gcd(a12b12_a, a12b12_e, a12b12_s)
    assert st_12["m_gcd"] == 12 and st_12["entity_copies_per_unit"] == {0: 1, 1: 1}
    lay_12_cyc = gate104.build_orbit_layout(
        a12b12_a, a12b12_e, a12b12_s, torch.arange(len(a12b12_a)), len(a12b12_a) + 2, device=cpu, use_cyclic_relsym=True,
    )
    assert lay_12_cyc is not None and lay_12_cyc.m == 12 and lay_12_cyc.k_orb == 12 and lay_12_cyc.unit_len == 7
    lay_12_toep = gate104.build_orbit_layout(
        a12b12_a, a12b12_e, a12b12_s, torch.arange(len(a12b12_a)), len(a12b12_a) + 2, device=cpu, use_cyclic_relsym=False,
    )
    assert lay_12_toep is not None and lay_12_toep.group_type == "toeplitz_exact" and lay_12_toep.k_orb == 23

    # A_4 B_2 -> M = 2, unit = A_2 B_1, toeplitz_exact rel_orb matches dense create_relative_encoding BIT-FOR-BIT!
    a4b2_a, a4b2_e, a4b2_s = _make_chain_ids([(0, 4, 5), (1, 2, 3)])
    st_42 = gate104.detect_stoichiometry_gcd(a4b2_a, a4b2_e, a4b2_s)
    assert st_42["m_gcd"] == 2 and st_42["entity_copies_per_unit"] == {0: 2, 1: 1}
    n_42 = len(a4b2_a)
    lay_42 = gate104.build_orbit_layout(a4b2_a, a4b2_e, a4b2_s, torch.arange(n_42), n_42, device=cpu)
    assert lay_42 is not None and lay_42.m == 2 and lay_42.k_orb == 3 and lay_42.group_type == "toeplitz_exact"
    assert lay_42.unit_len == 2 * 5 + 3
    res_42 = torch.cat([torch.arange(5).repeat(4), torch.arange(3).repeat(2)])
    batch_42 = {
        "asym_id": a4b2_a, "entity_id": a4b2_e, "sym_id": a4b2_s,
        "residue_index": res_42, "token_index": torch.arange(n_42),
    }
    rel_dense = af3_features.create_relative_encoding(batch_42)
    rel_orb = gate104.af3_relative_encoding_orb(batch_42, lay_42, use_cyclic_relsym=False)
    for u in range(2):
        for v in range(2):
            k_sl = int(lay_42.orbit_lut[u, v].item())
            want = rel_dense[lay_42.unit_idx[u][:, None], lay_42.unit_idx[v][None, :]]
            assert torch.equal(rel_orb[k_sl], want), f"A_4 B_2 rel_orb mismatch at (u={u}, v={v})"

    # A_4 B_1 -> M = 1 fallback (returns None)
    a4b1_a, a4b1_e, a4b1_s = _make_chain_ids([(0, 4, 5), (1, 1, 7)])
    st_41 = gate104.detect_stoichiometry_gcd(a4b1_a, a4b1_e, a4b1_s)
    assert st_41["m_gcd"] == 1 and st_41["eligible_m_ge_2"] is False
    assert gate104.build_orbit_layout(a4b1_a, a4b1_e, a4b1_s, torch.arange(len(a4b1_a)), len(a4b1_a), device=cpu) is None

    # A_1 -> M = 1 fallback (returns None)
    a1_a, a1_e, a1_s = _make_chain_ids([(0, 1, 10)])
    st_1 = gate104.detect_stoichiometry_gcd(a1_a, a1_e, a1_s)
    assert st_1["m_gcd"] == 1 and st_1["eligible_m_ge_2"] is False
    assert gate104.build_orbit_layout(a1_a, a1_e, a1_s, torch.arange(len(a1_a)), len(a1_a), device=cpu) is None

    # Unequal chain lengths for same entity -> fallback None
    asym_u = torch.tensor([0, 0, 0, 1, 1])
    ent_u = torch.tensor([0, 0, 0, 0, 0])
    sym_u = torch.tensor([1, 1, 1, 2, 2])
    st_u = gate104.detect_stoichiometry_gcd(asym_u, ent_u, sym_u)
    assert st_u["m_gcd"] == 2 and st_u["uniform_lengths"] is False and st_u["eligible_m_ge_2"] is False
    assert gate104.build_orbit_layout(asym_u, ent_u, sym_u, torch.arange(5), 5, device=cpu) is None


# ------------------------------------------------------------------ 4. Mac-Side Symbol & Hook Signature Verification


def test_mac_side_hook_symbol_and_signature_resolution() -> None:
    """Verify every patched symbol in src.models.af3.*, src.models.boltz2.*, and src.stacks.* exists with expected args."""
    expected_hooks: list[tuple[object, str, tuple[str, ...]]] = [
        # AF3 Stage 1B + Stage 0 hooks
        (af3_dm, "diffusion_static", ("p", "batch", "embeddings", "use_conditioning", "gathers", "cache_pair_logits", "after_pair_cond", "token_bias_projection", "attention_backend", "band_rows", "cache_dtype", "host_logits", "packed_cache")),
        (af3_dm, "diffusion_transformer", ("p", "act", "mask", "single_cond", "pair_cond", "num_blocks", "super_block_size", "num_head", "pair_logits", "attention_backend")),
        (af3_dm, "atom_cross_att_encoder", ("p", "batch", "name")),
        (af3_dm, "atom_cross_att_decoder", ("p", "token_act", "enc", "batch", "name")),
        (af3_dm, "create_relative_encoding", ("batch", "max_relative_idx", "max_relative_chain", "rows")),
        (af3_features, "create_relative_encoding", ("batch", "max_relative_idx", "max_relative_chain", "rows")),
        (af3_evo, "create_relative_encoding", ("batch", "max_relative_idx", "max_relative_chain", "rows")),
        (af3_evo, "seq_pair_embedding", ("p", "target_feat", "seq_mask")),
        (af3_evo, "embed_prev_pair", ("p", "pair_activations", "prev_pair", "band_rows")),
        (af3_evo, "embed_relative_encoding", ("p", "batch", "pair")),
        (af3_evo, "embed_bonds", ("p", "batch", "pair")),
        (af3_evo, "embed_pair_to_host", ("p", "batch", "target_feat", "stream", "recycled")),
        (af3_evo, "embed_template_pair", ("p", "batch", "pair_activations", "pair_mask")),
        (af3_evo, "embed_process_msa", ("p", "msa", "pair_activations", "pair_mask", "target_feat")),
        (af3_evo, "embed_single", ("p", "target_feat", "prev_single")),
        (af3_model_mod, "create_target_feat_embedding", ("p", "batch", "dtype", "gathers")),
        (af3_heads, "confidence_head", ("p", "dense_atom_positions", "embeddings")),
        (af3_heads, "distogram_head", ("p", "pair_act", "seq_mask")),
        # Boltz-2 Stage 1B + Stage 0 hooks
        (boltz2_dm, "diffusion_conditioning", ("params", "s_trunk", "z_trunk", "relative_position_encoding", "feats", "mode", "backend", "config", "probe", "band_rows", "packed_cache")),
        (boltz2_dm, "token_transformer", ("p", "a", "s", "cond", "mask", "multiplicity", "packed_logit_blocks")),
        (boltz2_dm, "atom_attention_encoder", ("p", "feats", "q", "c", "atom_enc_bias", "windows")),
        (boltz2_dm, "atom_attention_decoder", ("p", "a", "q", "c", "atom_dec_bias", "feats", "windows")),
        (boltz2_atom_attn, "attention_pair_bias", ("p", "s", "bias", "key_mask", "k_in", "num_heads", "multiplicity", "attention_backend")),
        (boltz2_embedders, "relative_position_encoding", ("p", "feats", "fix_sym_check", "cyclic_pos_enc", "rows")),
        (boltz2_embedders, "input_embedding", ("params", "feats", "config")),
        (boltz2_embedders.PairInit, "whole", ("self", "band_rows")),
        (boltz2_embedders, "recycle", ("params", "s_init", "z_init", "s", "z", "band_rows")),
        (boltz2_embedders, "recycle_single", ("params", "s_init", "s")),
        (boltz2_trunk, "template_module", ("params", "z", "feats", "pair_mask")),
        (boltz2_trunk, "msa_module", ("params", "z", "s_inputs", "feats")),
        (boltz2_trunk, "pairformer", ("params", "s", "z", "mask", "pair_mask", "num_blocks")),
        (boltz2_trunk, "streamed_pairformer", ("params", "s", "stream", "mask", "pair_mask", "num_blocks")),
        (boltz2_model, "_distogram", ("params", "pair", "band_rows", "device")),
        (boltz2_heads, "confidence", ("params", "s_inputs", "s", "z", "x_pred", "feats")),
        # Shared stacks (reused via Gate 103)
        (trunk_gpu, "pairformer_stack", ("blocks", "pair", "single", "pair_mask", "seq_mask", "policy", "conventions")),
        (trunk_host, "pairformer_stack", ("blocks", "stream", "single", "pair_mask", "seq_mask", "policy", "conventions")),
    ]
    for mod, attr, required_params in expected_hooks:
        assert hasattr(mod, attr), f"missing hook target {mod.__name__}.{attr}"
        fn = getattr(mod, attr)
        sig = inspect.signature(fn)
        for pname in required_params:
            assert pname in sig.parameters, f"{mod.__name__}.{attr} missing parameter {pname!r}; has {list(sig.parameters)}"


# ------------------------------------------------------------------ 5. CLI Parsers, Stage Check, Stage 0 Scan, Shell Syntax


def test_cli_parsers_stage_checks_stage0_scan_and_shell_syntax(tmp_path: Path) -> None:
    """Verify bash -n, executable bit, CLI defaults, --stage check entrypoints, and graceful missing-case Stage 0 scan."""
    assert JOB_SCRIPT.is_file()
    mode = JOB_SCRIPT.stat().st_mode
    assert bool(mode & stat.S_IXUSR), "gate104_symfold_whole_job.sh must be executable (chmod +x)"
    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    # Stage 1A CLI parser defaults & synthetic toggle
    a1 = trial1a.parse_args(["--stage", "trial", "--cases", "4k_10fd+8k_8vb4", "--models", "af3+boltz2", "--synthetic"])
    assert a1.stage == "trial" and a1.synthetic is True
    assert a1.l_orb_backend == "cute"
    a1_tr = trial1a.parse_args(["--stage", "trial", "--l-orb-backend", "triton"])
    assert a1_tr.l_orb_backend == "triton"
    assert trial1a._split_items(a1.cases) == ["4k_10fd", "8k_8vb4"]
    assert trial1a.main(["--stage", "check", "--device", "cpu"]) == 0

    # Stage 0 / 1B CLI parser defaults (score_workers=1, af3 fp32, boltz2 fp32)
    a2 = gate104.parse_args(["--stage", "bench_l4", "--out", str(tmp_path), "--cases", "4k_10fd+8k_8vb4"])
    assert a2.score_workers == 1
    assert a2.af3_l_orb_dtype == "fp32"
    assert a2.boltz2_l_orb_dtype == "fp32"
    assert gate104.main(["--stage", "check"]) == 0

    # Stage 0 scan gracefully records missing cases when prepared_dir is empty
    empty_prep = tmp_path / "empty_prep"
    empty_prep.mkdir()
    out_s0 = tmp_path / "s0_out"
    rc = gate104.main([
        "--stage", "profile_s0",
        "--out", str(out_s0),
        "--prepared-dir", str(empty_prep),
        "--scan-cases", "4k_10fd,8k_8vb4,16k_8wht",
        "--skip-gpu-profile",
    ])
    assert rc == 0
    s0_json = out_s0 / "gate104_stage0_profile.json"
    s0_md = out_s0 / "gate104_stage0_profile.md"
    assert s0_json.is_file() and s0_md.is_file()
    doc = json.loads(s0_json.read_text(encoding="utf-8"))
    assert len(doc["stoichiometry_scan"]) == 3
    assert all(r["status"] == "missing" for r in doc["stoichiometry_scan"])


def test_stage0_af3_bond_and_template_invariance_detection() -> None:
    """Verify Stage 0 inspect_batch_symmetry checks real AF3 bond keys AND template mask/positions invariance."""
    m, unit_len = 3, 4
    batch = gate104._make_tiny_af3_sym_batch(m, unit_len, pad_extra=2, seed=1048)
    n_pad = int(batch["seq_mask"].shape[0])

    # 1. Symmetric bonds (intra-copy bond (0, 1) replicated across all 3 copies) + symmetric templates
    poly_idxs = torch.tensor([[0, 1], [4, 5], [8, 9]], dtype=torch.int32)
    poly_mask = torch.ones((3, 2), dtype=torch.bool)
    lig_idxs = torch.zeros((1, 2), dtype=torch.int32)
    lig_mask = torch.zeros((1, 2), dtype=torch.bool)
    batch["tokens_to_polymer_ligand_bonds:gather_idxs"] = poly_idxs
    batch["tokens_to_polymer_ligand_bonds:gather_mask"] = poly_mask
    batch["tokens_to_ligand_ligand_bonds:gather_idxs"] = lig_idxs
    batch["tokens_to_ligand_ligand_bonds:gather_mask"] = lig_mask

    taa = torch.zeros((2, n_pad), dtype=torch.int32)
    taa[:, : m * unit_len] = torch.arange(unit_len, dtype=torch.int32).repeat(m)[None, :]
    tmask = torch.zeros((2, n_pad, 24), dtype=torch.bool)
    tmask[:, : m * unit_len, 0] = True
    tpos = torch.zeros((2, n_pad, 24, 3), dtype=torch.float32)
    pos_unit = torch.randn((2, unit_len, 24, 3), dtype=torch.float32)
    for u in range(m):
        tpos[:, u * unit_len : (u + 1) * unit_len] = pos_unit
    batch["template_aatype"] = taa
    batch["template_atom_mask"] = tmask
    batch["template_atom_positions"] = tpos

    meta_sym = gate104.inspect_batch_symmetry("af3", batch)
    assert meta_sym["bond_entries"] == 3
    assert meta_sym["bonds_cyclic_invariant"] is True
    assert meta_sym["template_copy_invariant"] is True
    assert meta_sym["template_atom_mask_copy_invariant"] is True
    assert meta_sym["template_atom_positions_copy_invariant"] is True

    # 2. Break template_atom_positions on copy 1 while keeping template_aatype identical -> MUST report False!
    batch_diff_pos = dict(batch)
    tpos_bad = tpos.clone()
    tpos_bad[0, unit_len, 0, 0] += 5.0
    batch_diff_pos["template_atom_positions"] = tpos_bad
    meta_bad_pos = gate104.inspect_batch_symmetry("af3", batch_diff_pos)
    assert meta_bad_pos["template_aatype_copy_invariant"] is True
    assert meta_bad_pos["template_atom_positions_copy_invariant"] is False
    assert meta_bad_pos["template_copy_invariant"] is False

    # 3. Break template_atom_mask on copy 2 -> MUST report False!
    batch_diff_mask = dict(batch)
    tmask_bad = tmask.clone()
    tmask_bad[0, 2 * unit_len, 0] = False
    batch_diff_mask["template_atom_mask"] = tmask_bad
    meta_bad_mask = gate104.inspect_batch_symmetry("af3", batch_diff_mask)
    assert meta_bad_mask["template_atom_mask_copy_invariant"] is False
    assert meta_bad_mask["template_copy_invariant"] is False

    # 4. Break covalent bond symmetry (only copy 0 has the bond) -> MUST report bonds_cyclic_invariant=False!
    batch_asym_bond = dict(batch)
    batch_asym_bond["tokens_to_polymer_ligand_bonds:gather_idxs"] = torch.tensor([[0, 1]], dtype=torch.int32)
    batch_asym_bond["tokens_to_polymer_ligand_bonds:gather_mask"] = torch.ones((1, 2), dtype=torch.bool)
    meta_bad_bond = gate104.inspect_batch_symmetry("af3", batch_asym_bond)
    assert meta_bad_bond["bond_entries"] == 1
    assert meta_bad_bond["bonds_cyclic_invariant"] is False


def test_worker_l4_graceful_oom_and_score_l3_report_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify worker_l4 records status='oom' with rc=0 on OutOfMemoryError and score_l3/report handle it cleanly."""
    from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
    from benchmarks.run import resfold_benchmark as bench_driver
    from benchmarks.run import resfold_e2e as e2e_driver

    folds_dir = tmp_path / "l4_folds"
    fake_batch_path = tmp_path / "batch.pkl.zst"
    fake_batch_path.write_bytes(b"")
    fake_ref_cif = tmp_path / "ref.cif"
    fake_ref_cif.write_text("data_ref\n", encoding="utf-8")

    fake_batch = {
        "token_pad_mask": torch.ones((1, 16), dtype=torch.float32),
        "asym_id": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
        "entity_id": torch.zeros((1, 16), dtype=torch.long),
        "sym_id": torch.tensor([[0] * 8 + [1] * 8], dtype=torch.long),
    }

    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda m, w: tmp_path / "w.pt")
    monkeypatch.setattr(e2e_driver, "_load_model_params", lambda ns, dev, wp: ({}, Boltz2Config()))
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda m, bp, dev: (fake_batch, 16, {}))
    monkeypatch.setattr(e2e_driver, "_extract_coords", lambda m, out: torch.zeros((1, 16, 3)))
    monkeypatch.setattr(
        bench_driver,
        "write_predicted_structures",
        lambda **kw: {"structure_root": str(Path(kw["structures_dir"])), "top_sample": 0, "ranking_score": 0.91, "real_atoms": 64},
    )

    def _fake_forward(model_name, arm_name, params, config, batch, ns, **kw):
        if arm_name == "ctrl_bf16_offload":
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.31 GiB")
        return {"sample_atom_coords": torch.zeros((1, 16, 3))}

    monkeypatch.setattr(gate104, "_run_gate104_fold_forward", _fake_forward)
    monkeypatch.setattr(gate104, "patch_gate104_stage1_runtime", lambda *a, **kw: contextlib.nullcontext({"l_orb_gib": 8.13}))

    # 1. OOM arm writes status='oom' record and exits rc=0 (allowing orchestrator to continue!)
    oom_cell = folds_dir / "boltz2" / "ctrl_bf16_offload" / "8k_8vb4" / "seed-1"
    rc_oom = gate104.main([
        "--stage", "worker_l4",
        "--worker-model", "boltz2",
        "--worker-arm", "ctrl_bf16_offload",
        "--worker-case", "8k_8vb4",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(oom_cell),
        "--worker-ref-cif", str(fake_ref_cif),
        "--device", "cpu",
        "--samples", "5",
        "--steps", "200",
    ])
    assert rc_oom == 0
    st_oom = json.loads((oom_cell / "status.json").read_text(encoding="utf-8"))
    rec_oom = json.loads((oom_cell / "record.json").read_text(encoding="utf-8"))
    assert st_oom["status"] == "oom" and st_oom["failure_class"] == "oom"
    assert rec_oom["status"] == "oom" and rec_oom["failure_class"] == "oom"
    assert "20.31 GiB" in rec_oom["first_error_line"]

    # 2. Candidate arm succeeds in same folds_dir
    fit_cell = folds_dir / "boltz2" / "stage1_symdiff_cyclic" / "8k_8vb4" / "seed-1"
    rc_fit = gate104.main([
        "--stage", "worker_l4",
        "--worker-model", "boltz2",
        "--worker-arm", "stage1_symdiff_cyclic",
        "--worker-case", "8k_8vb4",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(fit_cell),
        "--worker-ref-cif", str(fake_ref_cif),
        "--device", "cpu",
        "--samples", "5",
        "--steps", "200",
    ])
    assert rc_fit == 0
    assert json.loads((fit_cell / "status.json").read_text(encoding="utf-8"))["status"] == "fit"

    # 3. score_l3 + render_gate104_report handle mixed OOM + fit cleanly without crashing
    case_spec = bench_driver.CaseSpec(
        name="8k_8vb4", pdb_id="8VB4", tokens=16, case_dir=tmp_path,
        af3_batch=None, boltz2_batch=fake_batch_path, openfold3_batch=None,
        reference_cif=fake_ref_cif, fold_input=None,
    )
    monkeypatch.setattr(gate79, "discover_cases_multi_root", lambda root, names: [case_spec])
    monkeypatch.setattr(
        bench_driver,
        "_score_and_aggregate",
        lambda **kw: {
            "rows": [
                {"model": "boltz2", "arm": "ctrl_bf16_offload", "case": "8k_8vb4", "seed": 1, "status": "oom"},
                {
                    "model": "boltz2", "arm": "stage1_symdiff_cyclic", "case": "8k_8vb4", "seed": 1, "status": "fit",
                    "tm_score": 0.9123, "lddt": 0.8765, "clashes_top": 0.0,
                    "bond_outliers_top": 0.1, "angle_outliers_top": 0.2, "geometry_status": "PASS",
                },
            ],
        },
    )
    out_score = tmp_path / "score_out"
    rc_sc = gate104.main([
        "--stage", "score_l3",
        "--out", str(out_score),
        "--folds-dir", str(folds_dir),
        "--ctrl-folds-dir", str(tmp_path / "no_ext_ctrl"),
        "--prepared-dir", str(tmp_path),
        "--cases", "8k_8vb4",
        "--models", "boltz2",
        "--arms", "ctrl_bf16_offload,stage1_symdiff_cyclic",
    ])
    assert rc_sc == 0
    summary = json.loads((out_score / "gate104_summary.json").read_text(encoding="utf-8"))
    report_md = (out_score / "gate104_report.md").read_text(encoding="utf-8")
    l4_by_arm = {r["arm"]: r for r in summary["l4_rows"]}
    assert l4_by_arm["ctrl_bf16_offload"]["status"] == "oom"
    assert l4_by_arm["stage1_symdiff_cyclic"]["status"] == "fit"
    assert l4_by_arm["stage1_symdiff_cyclic"]["e2e_speedup"] is None  # baseline OOM'd, no invalid speedup ratio
    assert "`OOM`" in report_md and "0.9123" in report_md


# ------------------------------------------------------------------ 6. CuTe DSL Kernel Guardrails, AST ABI Check & Dispatch


def test_offset_l_orb_cute_no_silent_fallback_smem_and_ast_abi_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CuTe backend fails clearly on CPU/non-FP32, honors SMEM budget, and has exact C-ABI launch format."""
    # 1. SMEM budget checks matching _FlashFwd32Kernel
    smem_ieee = trial1a.estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=False)
    smem_tf32 = trial1a.estimate_cute_offset_l_orb_smem_bytes(48, allow_tf32=True)
    assert smem_ieee == 20224 <= constants.RTX_4090_SHARED_MEMORY
    assert smem_tf32 == 29696 <= constants.RTX_4090_SHARED_MEMORY
    assert trial1a.estimate_cute_offset_l_orb_smem_bytes(512, allow_tf32=False) > constants.RTX_4090_SHARED_MEMORY
    assert trial1a.estimate_cute_offset_l_orb_smem_bytes(512, allow_tf32=True) > constants.RTX_4090_SHARED_MEMORY

    # 2. CPU backend='cute' MUST fail clearly with RuntimeError mentioning 'no fallback'
    q = torch.randn((1, 2, 2, 8, 48), dtype=torch.float32)
    l_orb = torch.randn((2, 2, 8, 8), dtype=torch.float32)
    lut = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    with pytest.raises(RuntimeError, match="no fallback"):
        trial1a.offset_l_orb_flash_attention(q, q, q, l_orb, lut, backend="cute")

    # 3. Non-FP32 Q/K/V with backend='cute' MUST raise NotImplementedError (even if device check passes)
    monkeypatch.setattr(trial1a, "check_cute_device", lambda _dev: (9, 0))
    q_b16 = q.bfloat16()
    with pytest.raises(NotImplementedError, match="no fallback"):
        trial1a.offset_l_orb_flash_attention(q_b16, q_b16, q_b16, l_orb, lut, backend="cute")

    # 4. CPU AST / syntax check of _gate104_offset_l_orb_cute.py + exact launch_compiled format & ABI match
    assert CUTE_KERNEL_FILE.is_file()
    source = CUTE_KERNEL_FILE.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(CUTE_KERNEL_FILE))

    # Must NOT use `from __future__ import annotations` because @cute.jit / @cute.kernel need live annotations
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            imported = {alias.name for alias in node.names}
            assert "annotations" not in imported, "_gate104_offset_l_orb_cute.py must not defer annotations"

    # Extract _LAUNCH_FMT constant
    launch_fmt: str | None = None
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "_LAUNCH_FMT":
                    launch_fmt = ast.literal_eval(node.value)
    assert isinstance(launch_fmt, str) and len(launch_fmt) == 46

    # Extract _OffsetLOrbFlashFwd32Kernel.__call__ and .kernel parameter annotations
    kern_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_OffsetLOrbFlashFwd32Kernel"
    )
    call_fn = next(n for n in kern_cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    kernel_fn = next(n for n in kern_cls.body if isinstance(n, ast.FunctionDef) and n.name == "kernel")
    call_params = [arg for arg in call_fn.args.args if arg.arg != "self"]
    kernel_params = [arg for arg in kernel_fn.args.args if arg.arg != "self"]
    assert len(call_params) == len(launch_fmt)
    assert len(kernel_params) == len(launch_fmt) - 2

    # Verify every format char matches the exact CuTe annotation on __call__
    fmt_to_ann = {
        "q": "cutlass.Int64",
        "i": "cutlass.Int32",
        "f": "cutlass.Float32",
        "Q": "cuda.CUstream",
    }
    for idx, (ch, arg) in enumerate(zip(launch_fmt, call_params, strict=True)):
        ann_str = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        assert ann_str == fmt_to_ann[ch], f"slot {idx} ({arg.arg}): fmt={ch!r} expects {fmt_to_ann[ch]}, got {ann_str!r}"

    # Verify self.kernel(...) call inside __call__ forwards all kernel_params
    kernel_calls = [
        n for n in ast.walk(call_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "kernel"
    ]
    assert len(kernel_calls) == 1
    assert len(kernel_calls[0].args) == len(kernel_params)

    # Verify launch_compiled(...) in launch() passes exact raw arg count matching len(_LAUNCH_FMT)
    launch_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "launch")
    lc_calls = [
        n for n in ast.walk(launch_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "launch_compiled"
    ]
    assert len(lc_calls) == 1
    # Signature: launch_compiled(cache, key, builder_fn, fmt, *raw_args, device=...)
    raw_args = lc_calls[0].args[4:]
    assert len(raw_args) == len(launch_fmt)


def test_stage1b_af3_and_boltz2_dispatch_forwards_cute_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify AF3 & Boltz-2 Stage 1B transformers pass backend='cute' (not 'triton') when configured for CuTe."""
    recorded: list[tuple[str, str]] = []
    current_tag = ""

    def _spy_flash_attn(q, k, v, l_orb, orbit_lut, *, key_mask=None, scale=None, mask_value=1e9, allow_tf32=False, backend="triton", **kw):
        del allow_tf32, kw
        recorded.append((current_tag, backend))
        return trial1a.offset_l_orb_attention_ref(
            q, k, v, l_orb, orbit_lut, key_mask=key_mask, scale=scale, mask_value=mask_value,
        )

    monkeypatch.setattr(gate104, "offset_l_orb_flash_attention", _spy_flash_attn)
    cpu = torch.device("cpu")

    # 1. AF3 Stage 1B transformer dispatch with attention_backend="cute"
    current_tag = "af3"
    m_copies, unit_len = 2, 5
    af3_params = gate104._make_tiny_af3_diffusion_params(seed=1051)
    af3_head = AF3ParamScope(af3_params, af3_dm.HEAD_SCOPE)
    af3_batch = gate104._make_tiny_af3_sym_batch(m_copies, unit_len, pad_extra=2, seed=1051)
    af3_layout = gate104.build_orbit_layout_from_batch("af3", af3_batch, device=cpu, use_cyclic_relsym=False)
    assert af3_layout is not None
    n_pad = af3_layout.n_pad
    z_orb = torch.randn((af3_layout.k_orb, unit_len, unit_len, 32), dtype=torch.float32) * 0.2
    z_dense = torch.zeros((n_pad, n_pad, 32), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(z_orb, z_dense, af3_layout)
    af3_static = gate104.af3_diffusion_static_orbit(
        af3_head,
        af3_batch,
        {"pair": z_dense, "single": torch.randn((n_pad, 32)) * 0.2},
        layout=af3_layout,
        l_orb_dtype=torch.float32,
        use_cyclic_relsym=False,
        token_bias_projection="cublas",
        attention_backend=None,
    )
    assert isinstance(af3_static.token_pair_logits, gate104.OrbitTokenLogits)
    af3_out = gate104.af3_diffusion_transformer_orbit(
        af3_head.child("transformer"),
        torch.randn((1, n_pad, 64), dtype=torch.float32) * 0.2,
        af3_batch["seq_mask"][None].float(),
        torch.randn((n_pad, 32), dtype=torch.float32) * 0.2,
        af3_static.token_pair_logits,
        num_blocks=af3_dm.NUM_BLOCKS,
        super_block_size=af3_dm.SUPER_BLOCK_SIZE,
        num_head=16,
        attention_backend="cute",
    )
    assert af3_out.shape == (1, n_pad, 64)
    af3_backends = [b for tag, b in recorded if tag == "af3"]
    assert len(af3_backends) == af3_dm.NUM_BLOCKS and all(b == "cute" for b in af3_backends)

    # 2. Boltz-2 Stage 1B transformer dispatch with cond.backend="cute"
    current_tag = "boltz2"
    cfg = Boltz2Config(
        token_s=16, token_z=16, atom_s=16, atom_z=8,
        atom_encoder_depth=1, atom_decoder_depth=1, atom_heads=2,
        token_transformer_depth=2, token_transformer_heads=4,
        atoms_per_window_queries=8, atoms_per_window_keys=16,
    )
    b2_params = gate104._make_tiny_boltz2_diffusion_params(cfg, seed=1052)
    b2_feats = gate104._make_tiny_boltz2_sym_batch(m_copies, unit_len, cfg, pad_extra=2, compact=True, seed=1052)
    b2_layout = gate104.build_orbit_layout_from_batch("boltz2", b2_feats, device=cpu, use_cyclic_relsym=False)
    assert b2_layout is not None
    b2_z = torch.zeros((b2_layout.n_pad, b2_layout.n_pad, cfg.token_z), dtype=torch.float32)
    gate104.expand_orbit_layout_to_pair(torch.randn((3, unit_len, unit_len, cfg.token_z)) * 0.2, b2_z, b2_layout)
    b2_cond = gate104.boltz2_diffusion_conditioning_orbit(
        b2_params,
        torch.randn((1, b2_layout.n_pad, cfg.token_s)) * 0.2,
        b2_z,
        None,
        b2_feats,
        layout=b2_layout,
        l_orb_dtype=torch.float32,
        use_cyclic_relsym=False,
        backend="torch",
        config=cfg,
    )
    # Simulate CUDA CuTe backend recorded on OrbitDiffusionConditioning
    b2_cond_cute = dataclasses.replace(b2_cond, backend="cute")
    b2_out = gate104.boltz2_token_transformer_orbit(
        b2_params.scope(f"{boltz2_dm.SCORE_MODEL}.token_transformer"),
        torch.randn((2, b2_layout.n_pad, 2 * cfg.token_s), dtype=torch.float32) * 0.2,
        torch.randn((2, b2_layout.n_pad, 2 * cfg.token_s), dtype=torch.float32) * 0.2,
        b2_cond_cute,
        b2_feats["token_pad_mask"].repeat_interleave(2, 0).float(),
        multiplicity=2,
    )
    assert b2_out.shape == (2, b2_layout.n_pad, 2 * cfg.token_s)
    b2_backends = [b for tag, b in recorded if tag == "boltz2"]
    assert len(b2_backends) == 2 and all(b == "cute" for b in b2_backends)


def test_boltz2_confidence_no_host_logits_bit_identical(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _boltz2_confidence_no_host_logits matches boltz2_heads.confidence bit-for-bit without host logit allocs."""
    from tests.helpers.boltz2_batch import small_params, tiny_batch

    samples, n_tok = 2, 8
    params = small_params()
    feats = tiny_batch(n_tok)
    # Two equal-length chains of the same entity so inter-chain heads, pair_chains_iptm, and OrbitLayout all run.
    feats["asym_id"][0, :4] = 0
    feats["asym_id"][0, 4:] = 1
    feats["entity_id"][0, :] = 0
    feats["sym_id"][0, :4] = 0
    feats["sym_id"][0, 4:] = 1
    feats["residue_index"][0, 4:] = feats["residue_index"][0, :4]
    atoms = int(feats["atom_pad_mask"].shape[1])
    cfg = Boltz2Config()
    gen = torch.Generator().manual_seed(1053)
    s_inputs = torch.randn((1, n_tok, cfg.token_s), generator=gen)
    s = torch.randn((1, n_tok, cfg.token_s), generator=gen)
    z = torch.randn((1, n_tok, n_tok, cfg.token_z), generator=gen)
    x_pred = 4.0 * torch.randn((samples, atoms, 3), generator=gen)
    pdist = torch.randn((1, n_tok, n_tok, 64), generator=gen)
    num_bins = int(params.scope(f"{boltz2_heads.CONFIDENCE}.confidence_heads").get("to_pae_inter_logits.weight").shape[0])

    def _identity_pf(s_c, z_c, mask, pair_mask):
        del mask, pair_mask
        return s_c.float(), z_c

    _identity_pf.dtype = torch.float32
    _identity_pf.streamed = False

    def _streamed_identity_pf(s_c, stream, mask, pair_mask):
        del mask, pair_mask
        return s_c.float(), stream.grid

    _streamed_identity_pf.dtype = torch.float32
    _streamed_identity_pf.streamed = True
    _streamed_identity_pf.backend = "torch"

    ref_events: list[tuple[str, int | None]] = []
    ref = boltz2_heads.confidence(
        params, s_inputs, s, z, x_pred, feats, pdist, _identity_pf,
        probe=lambda st, sp: ref_events.append((st, sp)), band_rows=4,
    )
    ref_score = boltz2_heads.confidence_score(ref)
    assert ref["pae_logits"].shape == (samples, n_tok, n_tok, num_bins)
    assert ref["pde_logits"].shape == (samples, n_tok, n_tok, num_bins)

    # Guard torch.empty so any (samples, n, n, num_bins) host logit allocation fails immediately!
    orig_empty = torch.empty
    forbidden_shape = (samples, n_tok, n_tok, num_bins)

    def _guarded_empty(*size, **kwargs):
        shape = tuple(size[0]) if (len(size) == 1 and isinstance(size[0], (tuple, list, torch.Size))) else tuple(size)
        assert shape != forbidden_shape, f"forbidden host PAE/PDE logits allocation {shape}"
        return orig_empty(*size, **kwargs)

    monkeypatch.setattr(torch, "empty", _guarded_empty)

    metric_keys = (
        "pae",
        "pde",
        "plddt",
        "plddt_logits",
        "resolved_logits",
        "complex_plddt",
        "complex_iplddt",
        "complex_pde",
        "complex_ipde",
        "ptm",
        "iptm",
        "ligand_iptm",
        "protein_iptm",
    )

    def _assert_bit_identical(got: dict, events: list[tuple[str, int | None]]) -> None:
        assert events == ref_events
        assert got["pae_logits"] is None
        assert got["pde_logits"] is None
        for key in metric_keys:
            assert torch.equal(got[key], ref[key]), f"bit mismatch on {key}"
        assert set(got["pair_chains_iptm"]) == set(ref["pair_chains_iptm"])
        for i, row in ref["pair_chains_iptm"].items():
            assert set(got["pair_chains_iptm"][i]) == set(row)
            for j, val in row.items():
                assert torch.equal(got["pair_chains_iptm"][i][j], val), f"bit mismatch on pair_chains_iptm[{i}][{j}]"
        assert torch.equal(boltz2_heads.confidence_score(got), ref_score)

    # 1. Direct call (non-streamed)
    got_events: list[tuple[str, int | None]] = []
    got_direct = gate104._boltz2_confidence_no_host_logits(
        params, s_inputs, s, z, x_pred, feats, pdist, _identity_pf,
        probe=lambda st, sp: got_events.append((st, sp)), band_rows=4,
    )
    _assert_bit_identical(got_direct, got_events)

    # 2. Direct call (streamed HostGrid + PairStream path)
    got_stream_events: list[tuple[str, int | None]] = []
    got_stream = gate104._boltz2_confidence_no_host_logits(
        params, s_inputs, s, z, x_pred, feats, pdist, _streamed_identity_pf,
        probe=lambda st, sp: got_stream_events.append((st, sp)), band_rows=4,
    )
    _assert_bit_identical(got_stream, got_stream_events)

    # 3. Patched call via patch_gate104_stage1_runtime("boltz2", ...)
    layout = gate104.build_orbit_layout_from_batch("boltz2", feats, device=torch.device("cpu"), use_cyclic_relsym=False)
    assert layout is not None
    patched_events: list[tuple[str, int | None]] = []
    with gate104.patch_gate104_stage1_runtime(
        "boltz2", layout=layout, l_orb_dtype=torch.float32, use_cyclic_relsym=False, patch_pairformer=False,
    ):
        assert boltz2_heads.confidence is gate104._boltz2_confidence_no_host_logits
        got_patched = boltz2_heads.confidence(
            params, s_inputs, s, z, x_pred, feats, pdist, _identity_pf,
            probe=lambda st, sp: patched_events.append((st, sp)), band_rows=4,
        )
    _assert_bit_identical(got_patched, patched_events)
