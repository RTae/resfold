"""Unit tests for ``src/kernels/offset_bias_attention.py`` and ``src/kernels/_offset_bias_cute.py``."""

from __future__ import annotations

import ast
import math
from pathlib import Path

import pytest
import torch

from src.kernels import _offset_bias_cute, constants
from src.kernels.flash_attention import reference_attention
from src.kernels.offset_bias_attention import (
    estimate_cute_offset_bias_smem_bytes,
    offset_bias_attention,
    offset_bias_attention_ref,
    pad_bias_table_stride,
)
from tests.core.kernels.test_cute_dispatch import _check_dynamic_scf_stmts, _has_cute_decorator


def _cyclic_lut(m: int) -> torch.Tensor:
    u = torch.arange(m, dtype=torch.int32)[:, None]
    v = torch.arange(m, dtype=torch.int32)[None, :]
    return ((v - u) % m).to(torch.int32)


def _toeplitz_lut(m: int) -> torch.Tensor:
    u = torch.arange(m, dtype=torch.int32)[:, None]
    v = torch.arange(m, dtype=torch.int32)[None, :]
    return ((v - u) + (m - 1)).to(torch.int32)


def _d2_lut() -> torch.Tensor:
    u = torch.arange(4, dtype=torch.int32)[:, None]
    v = torch.arange(4, dtype=torch.int32)[None, :]
    return torch.bitwise_xor(u, v).to(torch.int32)


def _expand_dense_bias(bias_table: torch.Tensor, lut: torch.Tensor, unit_len: int) -> torch.Tensor:
    h = bias_table.shape[0]
    m = lut.shape[0]
    n = m * unit_len
    trimmed = bias_table[:, :, :, :unit_len]
    return trimmed[:, lut.long()].permute(0, 1, 3, 2, 4).reshape(h, n, n)


def test_offset_bias_cute_module_imports_cleanly_and_smem_fits_4090():
    # _offset_bias_cute must import cleanly on CPU-only macOS without cutlass/cuda.
    assert callable(_offset_bias_cute.launch)
    for d in (16, 32, 48, 64):
        for allow_tf32 in (False, True):
            smem = estimate_cute_offset_bias_smem_bytes(d, allow_tf32=allow_tf32)
            assert smem > 0
            assert smem <= constants.RTX_4090_SHARED_MEMORY
    with pytest.raises(ValueError, match="positive integer"):
        estimate_cute_offset_bias_smem_bytes(0)


@pytest.mark.parametrize(
    "m,lut_kind,unit_len,l_stride,d",
    [
        (2, "cyclic", 19, 32, 48),
        (2, "toeplitz", 19, 32, 48),
        (3, "cyclic", 19, 32, 48),
        (3, "toeplitz", 11, 16, 32),
        (4, "cyclic", 13, 16, 48),
        (4, "d2", 19, 32, 48),
    ],
)
@pytest.mark.parametrize("mask_mode", ["additive", "where"])
def test_offset_bias_attention_ref_exact_dense_parity_and_nan_pad_poison(
    m: int,
    lut_kind: str,
    unit_len: int,
    l_stride: int,
    d: int,
    mask_mode: str,
):
    g = torch.Generator().manual_seed(100 + 13 * m + unit_len)
    b, h = 2, 3
    if lut_kind == "cyclic":
        lut = _cyclic_lut(m)
        k_phys = m
    elif lut_kind == "toeplitz":
        lut = _toeplitz_lut(m)
        k_phys = 2 * m - 1
    else:
        lut = _d2_lut()
        k_phys = 4

    q = torch.randn((b, h, m, unit_len, d), generator=g, dtype=torch.float32) * 0.5
    k = torch.randn((b, h, m, unit_len, d), generator=g, dtype=torch.float32) * 0.5
    v = torch.randn((b, h, m, unit_len, d), generator=g, dtype=torch.float32) * 0.5
    bias_valid = torch.randn((h, k_phys, unit_len, unit_len), generator=g, dtype=torch.float32) * 0.5

    # Poison trailing stride padding [unit_len:l_stride] with NaN; attention must never read it.
    bias_table = torch.full((h, k_phys, unit_len, l_stride), float("nan"), dtype=torch.float32)
    bias_table[:, :, :, :unit_len] = bias_valid

    key_mask = torch.ones((b, m, unit_len), dtype=torch.bool)
    key_mask[0, -1, -3:] = False
    key_mask[1, 0, :2] = False

    n_tok = m * unit_len
    dense_bias = _expand_dense_bias(bias_table, lut, unit_len)
    expected = reference_attention(
        q.reshape(b, h, n_tok, d),
        k.reshape(b, h, n_tok, d),
        v.reshape(b, h, n_tok, d),
        bias=dense_bias[None].expand(b, h, n_tok, n_tok),
        key_mask=key_mask.reshape(b, n_tok),
        scale=1.0 / math.sqrt(d),
        mask_mode=mask_mode,
    ).reshape(b, h, m, unit_len, d)

    got_vec = offset_bias_attention_ref(q, k, v, bias_table, lut, key_mask=key_mask, mask_mode=mask_mode)
    got_chunk = offset_bias_attention_ref(
        q, k, v, bias_table, lut, key_mask=key_mask, mask_mode=mask_mode, force_chunked=True,
    )
    out_buf = torch.empty_like(v)
    got_disp = offset_bias_attention(
        q, k, v, bias_table, lut, key_mask=key_mask, mask_mode=mask_mode, backend="torch", out=out_buf,
    )

    assert got_disp is out_buf
    assert torch.isfinite(got_vec).all()
    assert torch.isfinite(got_chunk).all()
    torch.testing.assert_close(got_vec, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_chunk, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(got_disp, expected, atol=1e-5, rtol=1e-5)


def test_offset_bias_attention_bf16_bias_and_pad_helper():
    g = torch.Generator().manual_seed(42)
    b, h, m, unit_len, d = 1, 2, 3, 19, 48
    lut = _cyclic_lut(m)
    q = torch.randn((b, h, m, unit_len, d), generator=g, dtype=torch.float32) * 0.4
    k = torch.randn((b, h, m, unit_len, d), generator=g, dtype=torch.float32) * 0.4
    v = torch.randn((b, h, m, unit_len, d), generator=g, dtype=torch.float32) * 0.4
    bias_bf16 = torch.randn((h, m, unit_len, unit_len), generator=g, dtype=torch.bfloat16)

    padded = pad_bias_table_stride(bias_bf16, align=8)
    assert padded.shape == (h, m, unit_len, 24)
    assert torch.equal(padded[..., :unit_len], bias_bf16)
    assert bool((padded[..., unit_len:] == 0).all())

    got = offset_bias_attention(q, k, v, padded, lut, backend="torch")
    dense_bias = _expand_dense_bias(padded, lut, unit_len)
    expected = reference_attention(
        q.reshape(b, h, m * unit_len, d),
        k.reshape(b, h, m * unit_len, d),
        v.reshape(b, h, m * unit_len, d),
        bias=dense_bias[None],
        mask_mode="additive",
    ).reshape(b, h, m, unit_len, d)
    torch.testing.assert_close(got, expected, atol=1e-5, rtol=1e-5)


def test_offset_bias_attention_cute_refuses_cpu_and_invalid_inputs():
    q = torch.randn((1, 2, 2, 8, 48), dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    bias_table = torch.randn((2, 2, 8, 8), dtype=torch.bfloat16)
    lut = _cyclic_lut(2)

    with pytest.raises(RuntimeError, match="SM90"):
        offset_bias_attention(q, k, v, bias_table, lut, backend="cute")
    with pytest.raises(RuntimeError, match="SM90"):
        _offset_bias_cute.launch(q, k, v, bias_table, lut, None, 1.0, True, 1e9)
    with pytest.raises(ValueError, match="backend"):
        offset_bias_attention(q, k, v, bias_table, lut, backend="triton")
    with pytest.raises(ValueError, match="out of range"):
        offset_bias_attention_ref(q, k, v, bias_table, torch.tensor([[0, 2], [0, 0]], dtype=torch.int32))
    # CPU block_lut bounds are validated upfront even when backend='cute' is requested (no GPU sync).
    with pytest.raises(ValueError, match="out of range"):
        offset_bias_attention(q, k, v, bias_table, torch.tensor([[0, 2], [0, 0]], dtype=torch.int32), backend="cute")
    with pytest.raises(ValueError, match="mask_mode"):
        offset_bias_attention_ref(q, k, v, bias_table, lut, mask_mode="invalid")


def test_offset_bias_cute_ast_zero_triton_no_future_and_dynamic_scf_hygiene():
    path = Path(_offset_bias_cute.__file__)
    tree = ast.parse(path.read_text(), filename=str(path))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert "triton" not in imports
    assert "__future__" not in imports

    audited = 0
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and (item.name.startswith("kernel") or _has_cute_decorator(item)):
                    params = {a.arg for a in item.args.args}
                    _check_dynamic_scf_stmts(item.body, params, [], path.name, f"{node.name}.{item.name}")
                    audited += 1
    assert audited == 2
