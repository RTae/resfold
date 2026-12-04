"""CPU-safe unit tests for `benchmarks/kernels/cute_profile_ab.py`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.kernels import cute_profile_ab as mod


def test_check_stage_resolves_symbols_without_cuda(capsys):
    rc = mod.main(["--stage", "check"])
    assert rc == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["stage"] == "check"
    assert captured["passed"] is True
    assert all(captured["symbols_ok"].values())


def test_kabsch_rmsd_rotation_translation_and_chirality():
    pts = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 3.0, 0.0],
            [0.4, 0.7, 1.5],
            [1.1, 2.2, -0.8],
        ],
        dtype=torch.float32,
    )
    theta = 0.65
    rot_z = torch.tensor(
        [
            [torch.cos(torch.tensor(theta)), -torch.sin(torch.tensor(theta)), 0.0],
            [torch.sin(torch.tensor(theta)), torch.cos(torch.tensor(theta)), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    shifted = pts @ rot_z.T + torch.tensor([12.5, -4.0, 7.25])
    assert mod._kabsch_rmsd(shifted, pts) <= 1e-6

    # Reflection must not be zeroed out by proper Kabsch alignment (preserves L/D chirality).
    reflected = pts.clone()
    reflected[:, 2] *= -1.0
    assert mod._kabsch_rmsd(reflected, pts) > 0.1

    perturbed = pts.clone()
    perturbed[1, 1] += 1.0
    assert mod._kabsch_rmsd(perturbed, pts) > 0.1
    # Rigid rotation + translation has zero Kabsch RMSD while unaligned 3D RMSD is strictly larger.
    unaligned_3d = float(torch.sqrt(((shifted - pts) ** 2).sum(dim=-1).mean()).item())
    assert mod._kabsch_rmsd(shifted, pts) <= unaligned_3d


def test_parity_stage_cli_and_tensor_err_stats():
    args = mod.build_parser().parse_args(["--stage", "parity", "--steps", "3"])
    assert args.stage == "parity"
    assert args.steps == 3
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    b = torch.tensor([[1.0, 2.5], [3.0, 4.0]])
    stats = mod._tensor_err_stats(a, b)
    assert stats["all_finite"] is True
    assert stats["max_abs_diff"] == pytest.approx(0.5)
    assert stats["mean_abs_diff"] == pytest.approx(0.125)
    assert stats["ref_max_abs"] == pytest.approx(4.0)
    assert stats["ref_rms"] > 0.0
    assert 0.0 < stats["rel_l2"] < 0.2
    assert 0.9 < stats["cosine_sim"] <= 1.0

    big = torch.full((2_000_000,), 1.0, dtype=torch.bfloat16)
    big_stats = mod._tensor_err_stats(big, big)
    assert big_stats["cosine_sim"] <= 1.0
    assert big_stats["cosine_sim"] == pytest.approx(1.0)
    assert big_stats["rel_l2"] == 0.0

    with pytest.raises(ValueError, match="sizes"):
        mod._tensor_err_stats(torch.zeros(4), torch.zeros(5))


def test_parity_stage_helpers_unpack_pairformer_and_extract_pair():
    from src.runtime.host_grid import HostGrid
    from src.runtime.residual_pair_stream import ResidualPairStream

    t = torch.randn(4, 16, dtype=torch.bfloat16)
    assert mod._unpack_pairformer_single((object(), t)) is t
    assert mod._unpack_pairformer_single(t) is t
    with pytest.raises(TypeError, match="Tensor"):
        mod._unpack_pairformer_single((object(), "not-a-tensor"))

    z = (torch.randn(8, 8, 128) * 0.1).to(dtype=torch.bfloat16)
    out_tensor = mod._extract_pair_cpu(z)
    assert out_tensor.device.type == "cpu"
    assert tuple(out_tensor.shape) == (8, 8, 128)
    assert torch.equal(out_tensor, z)

    grid = HostGrid(8, 128, torch.bfloat16, pin=False)
    try:
        grid.copy_from_dense(z)
        out_grid = mod._extract_pair_cpu(grid)
    finally:
        grid.close()
    assert out_grid.device.type == "cpu"
    assert tuple(out_grid.shape) == (8, 8, 128)
    assert torch.equal(out_grid, z)

    stream = ResidualPairStream(8, "cpu", 4, fmt="mxfp8_i4lo", backend="torch")
    try:
        stream.initialize_from_tensor(z, band_rows=4)
        out_stream = mod._extract_pair_cpu(stream)
    finally:
        stream.close()
    assert out_stream.device.type == "cpu"
    assert tuple(out_stream.shape) == (8, 8, 128)
    assert bool(out_stream.isfinite().all().item())
    assert float((out_stream.float() - z.float()).abs().max().item()) < 0.05


def test_evt_self_gpu_us_and_cupti_summary_extract():
    dev_evt = SimpleNamespace(
        key="void _FlashFwd16Kernel()",
        device_type=torch.autograd.DeviceType.CUDA,
        self_device_time_total=600.0,
        self_cuda_time_total=None,
        count=4,
    )
    legacy_evt = SimpleNamespace(
        key="void _TrimulContractKernel()",
        device_type=torch.autograd.DeviceType.CUDA,
        self_device_time_total=None,
        self_cuda_time_total=300.0,
        count=2,
    )
    cpu_evt = SimpleNamespace(
        key="aten::empty",
        device_type=torch.autograd.DeviceType.CPU,
        self_device_time_total=9999.0,
        self_cuda_time_total=9999.0,
        count=20,
    )
    other_cuda = SimpleNamespace(
        key="void at::native::elementwise_kernel()",
        device_type=torch.autograd.DeviceType.CUDA,
        self_device_time_total=100.0,
        count=6,
    )

    assert mod._evt_self_gpu_us(dev_evt) == pytest.approx(600.0)
    assert mod._evt_self_gpu_us(legacy_evt) == pytest.approx(300.0)
    assert mod._is_cuda_kernel_evt(cpu_evt) is False

    fake_prof = SimpleNamespace(key_averages=lambda: [dev_evt, legacy_evt, cpu_evt, other_cuda])
    summary = mod._extract_cupti_summary(
        fake_prof,
        iters=2,
        wall_ms_per_call=1.25,
        cpu_dispatch_us_per_call=420.0,
    )
    # 1000 us total over 2 iters -> 0.5 ms per call; CPU event is excluded.
    assert summary["gpu_kernel_ms_per_call"] == pytest.approx(0.5)
    assert summary["host_gap_ms_per_call"] == pytest.approx(0.75)
    assert summary["kernel_launches_per_call"] == pytest.approx(6.0)
    assert summary["category_share_pct"] == {
        "flash_attention": 60.0,
        "triangle_multiplication": 30.0,
        "other": 10.0,
    }
    assert summary["top_kernels"][0]["name"] == "void _FlashFwd16Kernel()"

    empty_prof = SimpleNamespace(key_averages=lambda: [cpu_evt])
    with pytest.raises(RuntimeError, match="0.0 ms"):
        mod._extract_cupti_summary(empty_prof, iters=1, wall_ms_per_call=1.0, cpu_dispatch_us_per_call=10.0)


def test_benchmark_has_no_top_level_cutlass_or_cuda_import():
    src = Path(mod.__file__).read_text()
    head = src.split("def ", maxsplit=1)[0]
    assert "import cutlass" not in head
    assert "import cuda" not in head
