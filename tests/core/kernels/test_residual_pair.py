"""Unit and CUDA parity tests for Layer 1 trunk residual pair kernels (`src/kernels/residual_pair.py`)."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from src.kernels.residual_pair import (
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_add_band,
    pack_residual_pair_band,
    unpack_residual_pair_band,
    unpack_residual_pair_hi_band,
)

FORMATS = ("mxfp8_i4lo", "int4_i8lo")
TIGHT_RMSE = {"mxfp8_i4lo": 1e-2, "int4_i8lo": 5e-3}
CANARY = 0xA5

needs_cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
    reason="needs CUDA and Triton",
)


def _rel_rmse(got: torch.Tensor, want: torch.Tensor) -> float:
    diff = (got.float() - want.float()).pow(2).sum().sqrt()
    denom = want.float().pow(2).sum().sqrt().clamp_min(1e-12)
    return float((diff / denom).item())


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("shape", [(1, 1), (13, 37)])
def test_pack_unpack_rows_and_strided_columns_preserve_canaries(fmt, shape):
    d0, d1 = shape
    hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
    band = torch.randn(d0, d1, 128, dtype=torch.bfloat16, generator=torch.Generator().manual_seed(10 + d0))

    z_hi_rows_buf = torch.full((d0 + 4, d1, hi_bytes), CANARY, dtype=torch.uint8)
    z_hi_rows = z_hi_rows_buf[2:2 + d0]
    z_lo_rows = torch.empty((d0, d1, lo_bytes), dtype=torch.uint8)
    pack_residual_pair_band(band, z_hi_rows, z_lo_rows, fmt=fmt, backend="torch")
    assert z_hi_rows_buf[:2].eq(CANARY).all()
    assert z_hi_rows_buf[2 + d0:].eq(CANARY).all()

    rec_full = unpack_residual_pair_band(
        z_hi_rows, z_lo_rows, out=torch.empty_like(band), fmt=fmt, backend="torch"
    )
    rec_hi = unpack_residual_pair_hi_band(z_hi_rows, out=torch.empty_like(band), fmt=fmt, backend="torch")
    rmse_full = _rel_rmse(rec_full, band)
    rmse_hi = _rel_rmse(rec_hi, band)
    assert rec_full.isfinite().all() and rec_hi.isfinite().all()
    assert rmse_full < TIGHT_RMSE[fmt]
    assert rmse_full < rmse_hi

    z_hi_cols_buf = torch.full((d0, d1 + 5, hi_bytes), CANARY, dtype=torch.uint8)
    z_hi_cols = z_hi_cols_buf[:, 3:3 + d1]
    assert not z_hi_cols.is_contiguous() or d0 == 1
    z_lo_cols = torch.empty((d0, d1, lo_bytes), dtype=torch.uint8)
    pack_residual_pair_band(band, z_hi_cols, z_lo_cols, fmt=fmt, backend="torch")
    assert z_hi_cols_buf[:, :3].eq(CANARY).all()
    assert z_hi_cols_buf[:, 3 + d1:].eq(CANARY).all()
    assert torch.equal(z_hi_cols, z_hi_rows)
    assert torch.equal(z_lo_cols, z_lo_rows)

    rec_cols = unpack_residual_pair_band(
        z_hi_cols, z_lo_cols, out=torch.empty_like(band), fmt=fmt, backend="torch"
    )
    assert torch.equal(rec_cols, rec_full)


@pytest.mark.parametrize("fmt", FORMATS)
def test_value_regimes_zero_tiny_and_outliers(fmt):
    hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
    d0, d1 = 6, 11
    g = torch.Generator().manual_seed(21)

    zeros = torch.zeros((d0, d1, 128), dtype=torch.bfloat16)
    z_hi = torch.empty((d0, d1, hi_bytes), dtype=torch.uint8)
    z_lo = torch.empty((d0, d1, lo_bytes), dtype=torch.uint8)
    pack_residual_pair_band(zeros, z_hi, z_lo, fmt=fmt, backend="torch")
    assert unpack_residual_pair_band(z_hi, z_lo, out=torch.empty_like(zeros), fmt=fmt, backend="torch").eq(0).all()
    assert unpack_residual_pair_hi_band(z_hi, out=torch.empty_like(zeros), fmt=fmt, backend="torch").eq(0).all()

    tiny_e4 = (torch.randn((d0, d1, 128), generator=g) * 1e-4).to(torch.bfloat16)
    pack_residual_pair_band(tiny_e4, z_hi, z_lo, fmt=fmt, backend="torch")
    rec_tiny_e4 = unpack_residual_pair_band(z_hi, z_lo, out=torch.empty_like(tiny_e4), fmt=fmt, backend="torch")
    assert rec_tiny_e4.isfinite().all() and _rel_rmse(rec_tiny_e4, tiny_e4) < TIGHT_RMSE[fmt]

    # At 1e-6 scale, residual amax/qmax approaches float16 smallest subnormal (2^-24 ~ 5.96e-8), so check finiteness & floor bound.
    tiny = (torch.randn((d0, d1, 128), generator=g) * 1e-6).to(torch.bfloat16)
    pack_residual_pair_band(tiny, z_hi, z_lo, fmt=fmt, backend="torch")
    rec_tiny = unpack_residual_pair_band(z_hi, z_lo, out=torch.empty_like(tiny), fmt=fmt, backend="torch")
    assert rec_tiny.isfinite().all() and (rec_tiny.float() - tiny.float()).abs().max() <= 5e-7
    assert _rel_rmse(rec_tiny, tiny) < 0.15

    outliers = torch.randn((d0, d1, 128), generator=g).to(torch.bfloat16)
    outliers[..., ::32] = 10.0
    outliers[..., 1::32] = -10.0
    pack_residual_pair_band(outliers, z_hi, z_lo, fmt=fmt, backend="torch")
    rec_out = unpack_residual_pair_band(z_hi, z_lo, out=torch.empty_like(outliers), fmt=fmt, backend="torch")
    assert rec_out.isfinite().all() and _rel_rmse(rec_out, outliers) < TIGHT_RMSE[fmt]


@pytest.mark.parametrize("fmt", FORMATS)
def test_pack_residual_pair_add_band(fmt):
    hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
    d0, d1 = 7, 15
    base_exact = torch.full((d0, d1, 128), 1.5, dtype=torch.bfloat16)
    delta_exact = torch.full((d0, d1, 128), 0.25, dtype=torch.bfloat16)
    sum_exact = (base_exact + delta_exact).to(torch.bfloat16)

    hi_add = torch.empty((d0, d1, hi_bytes), dtype=torch.uint8)
    lo_add = torch.empty((d0, d1, lo_bytes), dtype=torch.uint8)
    hi_ref = torch.empty_like(hi_add)
    lo_ref = torch.empty_like(lo_add)
    pack_residual_pair_add_band(base_exact, delta_exact, hi_add, lo_add, fmt=fmt, backend="torch")
    pack_residual_pair_band(sum_exact, hi_ref, lo_ref, fmt=fmt, backend="torch")
    assert torch.equal(hi_add, hi_ref) and torch.equal(lo_add, lo_ref)

    g = torch.Generator().manual_seed(33)
    base = torch.randn((d0, d1, 128), dtype=torch.bfloat16, generator=g)
    delta = torch.randn((d0, d1, 128), dtype=torch.bfloat16, generator=g) * 0.5
    pack_residual_pair_add_band(base, delta, hi_add, lo_add, fmt=fmt, backend="torch")
    rec = unpack_residual_pair_band(hi_add, lo_add, out=torch.empty_like(base), fmt=fmt, backend="torch")
    target = base.float() + delta.float()
    assert rec.isfinite().all() and _rel_rmse(rec, target) < TIGHT_RMSE[fmt]


def test_residual_pair_validation_and_no_silent_triton_fallback(monkeypatch):
    hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
    band = torch.randn(4, 5, 128, dtype=torch.bfloat16)
    z_hi = torch.empty(4, 5, hi_bytes, dtype=torch.uint8)
    z_lo = torch.empty(4, 5, lo_bytes, dtype=torch.uint8)

    with pytest.raises(ValueError, match="residual pair fmt"):
        pack_residual_pair_band(band, z_hi, z_lo, fmt="fp4", backend="torch")
    with pytest.raises(ValueError, match="backend must be"):
        pack_residual_pair_band(band, z_hi, z_lo, fmt="mxfp8_i4lo", backend="cublas")
    with pytest.raises(ValueError, match="bfloat16"):
        pack_residual_pair_band(band.float(), z_hi, z_lo, fmt="mxfp8_i4lo", backend="torch")
    with pytest.raises(ValueError, match="bfloat16"):
        pack_residual_pair_band(band[:, ::2], z_hi[:, ::2], z_lo[:, ::2], fmt="mxfp8_i4lo", backend="torch")
    with pytest.raises(ValueError, match="128"):
        pack_residual_pair_band(
            torch.empty(4, 5, 127, dtype=torch.bfloat16), z_hi, z_lo, fmt="mxfp8_i4lo", backend="torch"
        )
    with pytest.raises(ValueError, match="spatial dimensions"):
        pack_residual_pair_band(
            torch.empty(0, 5, 128, dtype=torch.bfloat16),
            torch.empty(0, 5, hi_bytes, dtype=torch.uint8),
            torch.empty(0, 5, lo_bytes, dtype=torch.uint8),
            fmt="mxfp8_i4lo",
            backend="torch",
        )
    with pytest.raises(ValueError, match="spatial shape"):
        pack_residual_pair_add_band(band, torch.randn(3, 5, 128, dtype=torch.bfloat16), z_hi, z_lo, fmt="mxfp8_i4lo")
    with pytest.raises(ValueError, match="z_hi_slice"):
        pack_residual_pair_band(band, z_hi[..., :-1], z_lo, fmt="mxfp8_i4lo", backend="torch")
    with pytest.raises(ValueError, match="stride must be 1"):
        strided_hi = torch.empty(4, 5, hi_bytes * 2, dtype=torch.uint8)[..., ::2]
        pack_residual_pair_band(band, strided_hi, z_lo, fmt="mxfp8_i4lo", backend="torch")
    with pytest.raises(ValueError, match="z_lo_band"):
        pack_residual_pair_band(band, z_hi, z_lo.transpose(0, 1), fmt="mxfp8_i4lo", backend="torch")

    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        pack_residual_pair_band(band, z_hi, z_lo, fmt="mxfp8_i4lo", backend="cute")
    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        pack_residual_pair_add_band(band, band, z_hi, z_lo, fmt="mxfp8_i4lo", backend="cute")
    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        unpack_residual_pair_band(z_hi, z_lo, out=torch.empty_like(band), fmt="mxfp8_i4lo", backend="cute")
    with pytest.raises(NotImplementedError, match="CUTLASS CuTe"):
        unpack_residual_pair_hi_band(z_hi, out=torch.empty_like(band), fmt="mxfp8_i4lo", backend="cute")

    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    with pytest.raises(RuntimeError):
        pack_residual_pair_band(band, z_hi, z_lo, fmt="mxfp8_i4lo", backend="triton")
    with pytest.raises(RuntimeError):
        unpack_residual_pair_band(z_hi, z_lo, out=torch.empty_like(band), fmt="mxfp8_i4lo", backend="triton")
    with pytest.raises(RuntimeError):
        unpack_residual_pair_hi_band(z_hi, out=torch.empty_like(band), fmt="mxfp8_i4lo", backend="triton")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("axis", ["rows", "columns"])
def test_triton_matches_torch_on_cuda(fmt, axis):
    d0, d1 = 37, 65
    hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
    g = torch.Generator(device="cuda").manual_seed(99)
    band = torch.randn(d0, d1, 128, dtype=torch.bfloat16, device="cuda", generator=g)
    delta = torch.randn(d0, d1, 128, dtype=torch.bfloat16, device="cuda", generator=g) * 0.5

    if axis == "rows":
        z_hi_buf_t = torch.full((d0 + 8, d1, hi_bytes), CANARY, dtype=torch.uint8, device="cuda")
        z_hi_buf_r = z_hi_buf_t.clone()
        z_hi_t = z_hi_buf_t[4:4 + d0]
        z_hi_r = z_hi_buf_r[4:4 + d0]
    else:
        z_hi_buf_t = torch.full((d0, d1 + 8, hi_bytes), CANARY, dtype=torch.uint8, device="cuda")
        z_hi_buf_r = z_hi_buf_t.clone()
        z_hi_t = z_hi_buf_t[:, 4:4 + d1]
        z_hi_r = z_hi_buf_r[:, 4:4 + d1]
    z_lo_t = torch.empty((d0, d1, lo_bytes), dtype=torch.uint8, device="cuda")
    z_lo_r = torch.empty_like(z_lo_t)

    pack_residual_pair_band(band, z_hi_t, z_lo_t, fmt=fmt, backend="triton")
    pack_residual_pair_band(band, z_hi_r, z_lo_r, fmt=fmt, backend="torch")
    assert torch.equal(z_hi_buf_t, z_hi_buf_r)
    assert torch.equal(z_lo_t, z_lo_r)

    out_full_t = unpack_residual_pair_band(z_hi_t, z_lo_t, out=torch.empty_like(band), fmt=fmt, backend="triton")
    out_full_r = unpack_residual_pair_band(z_hi_r, z_lo_r, out=torch.empty_like(band), fmt=fmt, backend="torch")
    assert torch.equal(out_full_t, out_full_r)

    out_hi_t = unpack_residual_pair_hi_band(z_hi_t, out=torch.empty_like(band), fmt=fmt, backend="triton")
    out_hi_r = unpack_residual_pair_hi_band(z_hi_r, out=torch.empty_like(band), fmt=fmt, backend="torch")
    assert torch.equal(out_hi_t, out_hi_r)

    pack_residual_pair_add_band(band, delta, z_hi_t, z_lo_t, fmt=fmt, backend="triton")
    pack_residual_pair_add_band(band, delta, z_hi_r, z_lo_r, fmt=fmt, backend="torch")
    out_add_t = unpack_residual_pair_band(z_hi_t, z_lo_t, out=torch.empty_like(band), fmt=fmt, backend="triton")
    out_add_r = unpack_residual_pair_band(z_hi_r, z_lo_r, out=torch.empty_like(band), fmt=fmt, backend="torch")
    assert torch.equal(out_add_t, out_add_r)
    assert _rel_rmse(out_add_t, band.float() + delta.float()) < TIGHT_RMSE[fmt]
