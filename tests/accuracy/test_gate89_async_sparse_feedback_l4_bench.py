"""CPU unit tests for Gate 89 (Level-4 Real Async CPU-GPU Sparse Feedback Overlap Benchmark)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.utils.cpp_extension as cpp_ext

from benchmarks.kernels import gate89_async_sparse_feedback_l4_bench as gate89


def test_gate89_state_and_pcie_traffic_math() -> None:
    """Verify 4k/8k VRAM compression (~3.93x) and bidirectional PCIe cuts for dense/i4/p25 D2H."""
    t_dense = gate89.compute_gate89_state_and_traffic(8256, h2d_top_p=0.20, d2h_top_p=1.0, d2h_bits=8)
    t_i4 = gate89.compute_gate89_state_and_traffic(8256, h2d_top_p=0.20, d2h_top_p=1.0, d2h_bits=4)
    t_p25 = gate89.compute_gate89_state_and_traffic(8256, h2d_top_p=0.20, d2h_top_p=0.25, d2h_bits=8)

    assert t_dense["gpu_vram_compression"] > 3.9
    assert t_dense["gpu_z_hat_gib"] < 4.3
    assert t_dense["bidir_pcie_reduction_vs_dense_i8"] >= 1.65
    assert t_i4["bidir_pcie_reduction_vs_dense_i8"] >= 2.80
    assert t_p25["bidir_pcie_reduction_vs_dense_i8"] >= 4.35
    assert t_p25["d2h_gib_per_sublayer"] < 0.30 * t_dense["d2h_gib_per_sublayer"]

    smem = gate89._estimate_gate89_smem_bytes()
    for k, v in smem.items():
        if k != "rtx4090_smem_limit_bytes":
            assert v <= gate89.RTX4090_SMEM_LIMIT_BYTES


@pytest.mark.parametrize("d2h_bits", [8, 4])
def test_gate89_cpu_accumulate_and_select_conserves_and_clears(d2h_bits: int) -> None:
    """CPU worker must accumulate D2H packets into E_cpu, select top-k deterministically, and zero pushed tiles."""
    gen = torch.Generator(device="cpu").manual_seed(8901 + d2h_bits)
    n_tiles = 16
    c = gate89.C_PAIR
    p = gate89.TILE_PIXELS
    e_q = torch.zeros((n_tiles, p, c), dtype=torch.int8)
    e_s = torch.zeros((n_tiles, c), dtype=torch.float16)
    e_rms = torch.zeros((n_tiles,), dtype=torch.float32)
    accum_delta = torch.zeros((n_tiles,), dtype=torch.float32)
    valid_counts = torch.full((n_tiles,), float(p), dtype=torch.float32)

    # Inject strong remainder + delta ONLY on tiles [2, 5, 11].
    hot = [2, 5, 11]
    rem_f = torch.randn((n_tiles, p, c), generator=gen) * 0.05
    for h in hot:
        rem_f[h] += 1.5
    qmax = gate89.INT8_QMAX if d2h_bits == 8 else gate89.INT4_QMAX
    rem_s = (rem_f.abs().amax(dim=1) / qmax).clamp(max=gate89.FP16_MAX).to(torch.float16)
    safe_s = torch.where(rem_s.float() > gate89.SCALE_FLOOR, rem_s.float(), torch.ones_like(rem_s.float()))
    q_r = torch.round(rem_f / safe_s.unsqueeze(1)).clamp(-qmax, qmax)
    if d2h_bits == 8:
        rem_q = q_r.to(torch.int8)
    else:
        u4 = (q_r.to(torch.int32) + gate89.INT4_BIAS).view(n_tiles, p, gate89.HALF_C_PAIR, 2)
        rem_q = (u4[..., 0] | (u4[..., 1] << 4)).to(torch.uint8)

    d2h_ids = torch.arange(n_tiles, dtype=torch.int32)
    delta_rms = torch.full((n_tiles,), 0.01, dtype=torch.float32)
    for h in hot:
        delta_rms[h] = 0.8

    corr_q = torch.zeros((4, p, c), dtype=torch.int8)
    corr_s = torch.zeros((4, c), dtype=torch.float16)
    tile_slot = torch.full((n_tiles,), -1, dtype=torch.int32)

    sel_k = gate89.cpu_accumulate_and_select_torch(
        e_q, e_s, e_rms, accum_delta, valid_counts,
        rem_q, rem_s, d2h_ids, delta_rms,
        corr_q, corr_s, tile_slot,
        k_d2h=n_tiles, k_h2d=3, d2h_bits=d2h_bits,
    )
    assert sel_k == 3
    selected = sorted(torch.nonzero(tile_slot >= 0, as_tuple=False).squeeze(-1).tolist())
    assert selected == hot, f"Expected hotspot tiles {hot}, got {selected}"
    # Pushed tiles must be zeroed in E_cpu (exact conservation), unselected tiles retained.
    for h in hot:
        assert int(e_q[h].abs().max().item()) == 0
        assert float(e_rms[h].item()) == 0.0
        slot = int(tile_slot[h].item())
        assert float(corr_s[slot].abs().max().item()) > 0.0
    for tid in range(n_tiles):
        if tid not in hot:
            assert float(e_rms[tid].item()) > 0.0


def test_gate89_arm_validation_and_rejections() -> None:
    assert gate89.validate_arms(["bf16_resident", "g89_d1_p20_i4d2h"]) == ["bf16_resident", "g89_d1_p20_i4d2h"]
    with pytest.raises(ValueError, match="unsupported arm"):
        gate89.validate_arms(["missing_arm"])
    with pytest.raises(ValueError, match="lag must be"):
        gate89.Gate89Arm("bad", kind="feedback", lag=0)
    with pytest.raises(ValueError, match="d2h_bits must be"):
        gate89.Gate89Arm("bad", kind="feedback", d2h_bits=6)
    with pytest.raises(ValueError, match="h2d_top_p must lie"):
        gate89.Gate89Arm("bad", kind="feedback", h2d_top_p=1.5)


def test_gate89_stage_check_passes_on_cpu() -> None:
    """Full CPU check covers aligned N=48 and padded masked-tail N=50 across d=1/d=2 and INT8/INT4/sparse D2H."""
    res = gate89.run_cpu_check()
    assert res["passed"] is True, f"Gate 89 CPU check failed: {res}"
    assert len(res["cases"]) == 8
    for name, c in res["cases"].items():
        assert c["sync_eq_async_bit_identical"] is True, name
        assert c["det2x"] is True, name
        assert c["pad_zero"] is True, name


def test_gate89_gpu_driver_matches_gate72_extension_and_runner_signatures() -> None:
    """Guard against tuple-unpack and signature drift between Gate 89 and Gate 72 helpers."""
    import inspect
    from pathlib import Path

    from benchmarks.kernels import _gate72_cublaslt_nvfp4 as g72_ext
    from benchmarks.kernels import gate72_nvfp4_trimul_trial as g72_tri

    # Gate 72 loader returns (ext, ext_info) and verifiers accept (ext, device, workspace).
    sig_verify = list(inspect.signature(g72_ext.verify_nvfp4_nonuniform_scales).parameters)
    assert sig_verify[:3] == ["ext", "device", "workspace"]
    sig_load = list(inspect.signature(g72_tri.load_real_af3_block0_input).parameters)
    assert sig_load[:3] == ["case_dir", "weights_path", "device"]
    sig_runner = list(inspect.signature(g72_tri.NVFP4TriMulRunner.__init__).parameters)
    assert sig_runner[:3] == ["self", "w", "act_template"]

    src = Path(gate89.__file__).read_text(encoding="utf-8")
    assert "ext, _ext_info = load_gate72_cublaslt_extension(" in src
    assert "verify_nvfp4_nonuniform_scales(ext, device, workspace)" in src
    assert "load_real_af3_block0_input(cdir, w_path, device)" in src
    assert "fused_stages=True" in src
    assert "#define TORCH_EXTENSION_NAME" in src
    # Triton 3.8 rejects annotated non-constexpr module globals (`x: tl.constexpr = val`).
    assert ": tl.constexpr =" not in src
    assert "tl.constexpr(8)" in src


def test_gate89_default_arms_and_precheck_mirror_requested_conserving_arms() -> None:
    """Default GPU arms keep all conserving arms, exclude refuted lossy p25d2h, and precheck mirrors all timed feedback arms."""
    assert gate89.DEFAULT_ARM_NAMES == (
        "bf16_resident",
        "nvfp4_bf16_state",
        "g89_d1_p100_i8d2h",
        "g89_d1_p20_i8d2h",
        "g89_d1_p20_i4d2h",
        "g89_d2_p20_i4d2h",
    )
    assert gate89.select_gpu_precheck_arms(gate89.DEFAULT_ARM_NAMES) == (
        "g89_d1_p100_i8d2h",
        "g89_d1_p20_i8d2h",
        "g89_d1_p20_i4d2h",
        "g89_d2_p20_i4d2h",
    )
    # Lossy p25d2h remains valid if explicitly requested and is then included in precheck.
    explicit = gate89.validate_arms(["bf16_resident", "g89_d1_p20_p25d2h"])
    assert gate89.select_gpu_precheck_arms(explicit) == ("g89_d1_p20_p25d2h",)


@pytest.mark.parametrize("n_tok,n_valid", [(48, 48), (50, 48)])
def test_gate89_vectorized_init_and_reconstruct_preserve_accuracy_and_masks(n_tok: int, n_valid: int) -> None:
    """Vectorized init_from_dense_cpu and reconstruct_dense_cpu must accurately reconstruct valid entries and zero masked tail."""
    gen = torch.Generator(device="cpu").manual_seed(8960 + n_tok)
    act = (torch.randn((n_tok, n_tok, gate89.C_PAIR), generator=gen) * 1.5 + 0.5).to(torch.bfloat16)
    idx = torch.arange(n_tok)
    act[idx, idx] *= 25.0
    m1d = torch.zeros(n_tok, dtype=torch.bool)
    m1d[:n_valid] = True
    mask2d = (m1d[:, None] & m1d[None, :]).to(torch.bfloat16)
    act = torch.where(mask2d.bool().unsqueeze(-1), act, torch.zeros_like(act))

    st = gate89.Gate89FeedbackState(n_tok, gate89.C_PAIR, torch.device("cpu"), pin_host=False)
    st.init_from_dense_cpu(act, mask2d, band_rows=32)

    # Inject one synthetic sparse inflight packet on tile 1 to exercise the sparse reconstruct path too.
    t_slot = torch.full((st.n_tiles,), -1, dtype=torch.int32)
    t_slot[1] = 0
    cq = torch.zeros((1, gate89.TILE_PIXELS, gate89.C_PAIR), dtype=torch.int8)
    cs = torch.zeros((1, gate89.C_PAIR), dtype=torch.float16)
    cq[0] = st.e_q[1]
    cs[0] = st.e_s[1]
    st.e_q[1].zero_()
    st.e_s[1].zero_()

    rec = st.reconstruct_dense_cpu(mask2d, include_e_cpu=True, inflight_packets=[(t_slot, cq, cs)])
    err = gate89._chunked_rel_rms(rec, act, mask2d)
    assert err["rel_rms"] < 5e-3, f"Reconstructed dense state drifted: {err}"
    # Diagonal entries are stored centered in BF16 (diag_1d = (act - mu).bf16), so reconstruct matches that exact bit pattern.
    mu = st.mu_stored.float()
    expected_diag = ((act[idx[:n_valid], idx[:n_valid]].float() - mu).to(torch.bfloat16).float() + mu).to(torch.bfloat16)
    assert torch.equal(rec[idx[:n_valid], idx[:n_valid]], expected_diag)
    if n_valid < n_tok:
        assert float(rec[~mask2d.bool()].abs().max().item()) == 0.0


def test_gate89_cpu_omp_compile_flags_and_ninja_load_inline_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify -std=c++20 flags, with_cuda=False, and unique per-job/process build-dir isolation."""
    linux_cflags, linux_ldflags = gate89._gate89_omp_compile_flags("linux")
    assert "-std=c++20" in linux_cflags and "-std=c++17" not in linux_cflags
    assert "-fopenmp" in linux_cflags and "-fopenmp" in linux_ldflags
    darwin_cflags, darwin_ldflags = gate89._gate89_omp_compile_flags("darwin")
    assert "-std=c++20" in darwin_cflags and "-std=c++17" not in darwin_cflags
    assert "-fopenmp" not in darwin_cflags and darwin_ldflags == []

    # Simulate pre-existing gate72 / stale build files in the shared --ext-build-dir.
    stale_main = tmp_path / "main.cpp"
    stale_ninja = tmp_path / "build.ninja"
    stale_main.write_text("// gate72 stale main.cpp\n", encoding="utf-8")
    stale_ninja.write_text("# gate72 stale build.ninja\n", encoding="utf-8")

    monkeypatch.setenv("SLURM_JOB_ID", "424242")
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_CACHE", {})
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_INFO", {})
    monkeypatch.setattr(gate89.shutil, "which", lambda name: "/usr/bin/ninja" if name == "ninja" else None)

    calls: list[dict[str, object]] = []

    def _fake_load_inline(**kwargs):
        calls.append(dict(kwargs))
        return SimpleNamespace(accumulate_and_select_omp=lambda *args: None)

    monkeypatch.setattr(cpp_ext, "load_inline", _fake_load_inline)

    ext1 = gate89.load_gate89_cpu_omp_extension(build_dir=tmp_path)
    assert ext1 is not None
    info1 = gate89.get_gate89_cpu_omp_build_info(build_dir=tmp_path)
    assert info1["status"] == "loaded"
    assert info1["build_method"] == "torch_load_inline"

    # Simulate a second concurrent process / job sharing the same base build_dir.
    gate89._CPU_OMP_EXT_CACHE.clear()
    gate89._CPU_OMP_EXT_INFO.clear()
    ext2 = gate89.load_gate89_cpu_omp_extension(build_dir=tmp_path)
    assert ext2 is not None
    assert len(calls) == 2

    bdir1 = Path(str(calls[0]["build_directory"]))
    bdir2 = Path(str(calls[1]["build_directory"]))
    assert bdir1 != bdir2
    for call, bdir in zip(calls, (bdir1, bdir2), strict=True):
        cflags = list(call["extra_cflags"])
        assert "-std=c++20" in cflags and "-std=c++17" not in cflags
        assert call["with_cuda"] is False
        assert bdir != tmp_path and bdir.parent == tmp_path and bdir.is_dir()
        assert f"j424242_p{os.getpid()}_" in bdir.name

    assert stale_main.read_text(encoding="utf-8") == "// gate72 stale main.cpp\n"
    assert stale_ninja.read_text(encoding="utf-8") == "# gate72 stale build.ninja\n"

    # build_dir=None also creates an isolated temp directory without error.
    gate89._CPU_OMP_EXT_CACHE.clear()
    gate89._CPU_OMP_EXT_INFO.clear()
    ext_default = gate89.load_gate89_cpu_omp_extension(build_dir=None)
    assert ext_default is not None
    default_bdir = Path(str(calls[-1]["build_directory"]))
    try:
        assert default_bdir.is_dir()
        assert f"gate89_cpu_omp_ext_j424242_p{os.getpid()}_" in default_bdir.name
    finally:
        shutil.rmtree(default_bdir, ignore_errors=True)


def test_gate89_cpu_omp_direct_cxx_uses_cpp20_no_cuda_kwarg_and_isolated_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Direct compiler fallback uses -std=c++20, calls real PyTorch 2.14 CPU path helpers without cuda=False, and isolates outputs."""
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_CACHE", {})
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_INFO", {})

    def _fake_which(name: str) -> str | None:
        if name == "ninja":
            return None
        if name == "g++":
            return "/usr/bin/g++"
        return None

    captured_cmds: list[list[str]] = []

    def _fake_run(cmd, **_kwargs):
        captured_cmds.append(list(cmd))
        out_path = Path(cmd[cmd.index("-o") + 1])
        out_path.write_bytes(b"fake-so")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    class _FakeLoader:
        def exec_module(self, mod) -> None:
            mod.accumulate_and_select_omp = lambda *args: None

    monkeypatch.setattr(gate89.shutil, "which", _fake_which)
    monkeypatch.setattr(gate89.subprocess, "run", _fake_run)
    monkeypatch.setattr(
        gate89.importlib.util,
        "spec_from_file_location",
        lambda name, _path: SimpleNamespace(name=name, loader=_FakeLoader()),
    )
    monkeypatch.setattr(gate89.importlib.util, "module_from_spec", lambda _spec: SimpleNamespace())

    ext = gate89.load_gate89_cpu_omp_extension(build_dir=tmp_path)
    assert ext is not None and hasattr(ext, "accumulate_and_select_omp")
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    assert "-shared" in cmd and "-fPIC" in cmd
    assert "-std=c++20" in cmd and "-std=c++17" not in cmd
    assert "-ltorch_cpu" in cmd and "-ltorch_python" in cmd
    assert any(tok.startswith("-I") for tok in cmd)
    assert any(tok.startswith("-L") for tok in cmd)

    so_path = Path(cmd[cmd.index("-o") + 1])
    cpp_path = so_path.parent / "gate89_cpu_feedback_omp_ext.cpp"
    assert cpp_path.is_file()
    assert so_path.parent != tmp_path and so_path.parent.parent == tmp_path

    info = gate89.get_gate89_cpu_omp_build_info(build_dir=tmp_path)
    assert info["status"] == "loaded"
    assert info["build_method"] == "direct_cxx"
    assert info["build_dir"] == str(so_path.parent)
    assert info["error"] is None


def test_gate89_cpu_omp_build_failures_log_diagnostics_and_fallback_cleanly(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Compilation/tooling failures log clear diagnostics to stderr and record structured metadata while returning None."""
    # 1. Host lacks ninja and any C++ compiler -> clean None fallback + clear warning.
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_CACHE", {})
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_INFO", {})
    monkeypatch.setattr(gate89.shutil, "which", lambda _name: None)

    assert gate89.load_gate89_cpu_omp_extension(build_dir=tmp_path) is None
    err_no_cxx = capsys.readouterr().err
    assert "[gate89] WARNING:" in err_no_cxx
    assert "no C++ compiler" in err_no_cxx
    assert "torch_chunked" in err_no_cxx
    info_no_cxx = gate89.get_gate89_cpu_omp_build_info(build_dir=tmp_path)
    assert info_no_cxx["status"] == "failed"
    assert info_no_cxx["build_method"] == "direct_cxx"
    assert "no C++ compiler" in str(info_no_cxx["error"])

    # 2. Direct compiler returns non-zero (e.g., host lacks OpenMP headers) -> stderr + metadata preserve error.
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_CACHE", {})
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_INFO", {})
    monkeypatch.setattr(gate89.shutil, "which", lambda name: "/usr/bin/g++" if name == "g++" else None)
    monkeypatch.setattr(
        gate89.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            cmd, 1, stdout="", stderr="fatal error: omp.h: No such file or directory\n"
        ),
    )

    assert gate89.load_gate89_cpu_omp_extension(build_dir=tmp_path) is None
    err_cxx_fail = capsys.readouterr().err
    assert "[gate89] WARNING:" in err_cxx_fail
    assert "rc=1" in err_cxx_fail
    assert "omp.h: No such file or directory" in err_cxx_fail
    info_cxx_fail = gate89.get_gate89_cpu_omp_build_info(build_dir=tmp_path)
    assert info_cxx_fail["status"] == "failed"
    assert "rc=1" in str(info_cxx_fail["error"])
    assert "omp.h: No such file or directory" in str(info_cxx_fail["stderr_snippet"])

    # 3. load_inline raises an exception -> stderr + metadata preserve exception details.
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_CACHE", {})
    monkeypatch.setattr(gate89, "_CPU_OMP_EXT_INFO", {})
    monkeypatch.setattr(gate89.shutil, "which", lambda name: "/usr/bin/ninja" if name == "ninja" else None)

    def _boom(**_kwargs):
        raise RuntimeError("ninja build failed: cannot find -lgomp")

    monkeypatch.setattr(cpp_ext, "load_inline", _boom)

    assert gate89.load_gate89_cpu_omp_extension(build_dir=tmp_path) is None
    err_ninja_fail = capsys.readouterr().err
    assert "[gate89] WARNING:" in err_ninja_fail
    assert "RuntimeError" in err_ninja_fail
    assert "cannot find -lgomp" in err_ninja_fail
    info_ninja_fail = gate89.get_gate89_cpu_omp_build_info(build_dir=tmp_path)
    assert info_ninja_fail["status"] == "failed"
    assert info_ninja_fail["build_method"] == "torch_load_inline"
    assert info_ninja_fail["error"] == "RuntimeError"
    assert "cannot find -lgomp" in str(info_ninja_fail["stderr_snippet"])
