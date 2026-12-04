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
    assert 0.0 < stats["rel_l2"] < 0.2
    assert 0.9 < stats["cosine_sim"] <= 1.0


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
