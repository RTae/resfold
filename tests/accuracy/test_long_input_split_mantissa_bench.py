"""CPU unit and integration tests for the long-input split-mantissa scaling benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.accuracy import long_input_split_mantissa_bench as bench
from src.models.af3.buckets import bucket_sizes
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.stacks import gpu as gpu_stacks
from src.stacks import host as host_stacks


@pytest.mark.parametrize("mode,expected_bytes", [("mxfp8_i4lo", (132, 72)), ("int4_i8lo", (72, 136))])
@pytest.mark.parametrize("axis", ["rows", "columns"])
@pytest.mark.parametrize("n,start,stop", [(1, 0, 1), (19, 0, 7), (37, 24, 37)])
def test_split_band_pack_unpack_torch_row_col_and_tails(
    mode: str,
    expected_bytes: tuple[int, int],
    axis: str,
    n: int,
    start: int,
    stop: int,
) -> None:
    hi_bytes, lo_bytes = bench.SPLIT_FORMAT_BYTES[mode]
    assert (hi_bytes, lo_bytes) == expected_bytes

    width = stop - start
    shape = (width, n, bench.PAIR_CHANNELS) if axis == "rows" else (n, width, bench.PAIR_CHANNELS)
    g = torch.Generator().manual_seed(101 + n * 7 + start + (0 if axis == "rows" else 31))
    x = torch.randn(shape, generator=g, dtype=torch.float32) * 1.5
    if shape[0] > 1 and shape[1] > 1:
        x[..., 0] *= 10.0  # outlier channel across multi-pair grid
        x[0, 0, :] = 0.0   # zero-scale guard
        x[1, 1, :] = 1e-6  # tiny-value fp16 underflow guard
    x_bf16 = x.to(torch.bfloat16).contiguous()

    sentinel = 0x5A
    z_hi_full = torch.full((n, n, hi_bytes), sentinel, dtype=torch.uint8)
    z_hi_slice = z_hi_full[start:stop] if axis == "rows" else z_hi_full[:, start:stop]
    lo_shape = (width, n, lo_bytes) if axis == "rows" else (n, width, lo_bytes)
    z_lo_band = torch.empty(lo_shape, dtype=torch.uint8)

    bench.pack_z_split_band(x_bf16, z_hi_slice, z_lo_band, mode=mode, backend="torch")
    out = torch.empty_like(x_bf16)
    ret = bench.unpack_z_split_band(z_hi_slice, z_lo_band, out=out, mode=mode, backend="torch")

    assert ret is out
    assert torch.isfinite(out).all()
    if shape[0] > 1 and shape[1] > 1:
        assert torch.equal(out[0, 0], torch.zeros(bench.PAIR_CHANNELS, dtype=torch.bfloat16))

    rel_l2 = float((out.float() - x_bf16.float()).norm().item()) / max(float(x_bf16.float().norm().item()), 1e-12)
    assert rel_l2 < 0.005, f"{mode} ({axis}, n={n}, [{start}:{stop})) rel_l2={rel_l2:.6f}"

    # Verify non-slice regions of z_hi_full were untouched.
    outside = torch.ones((n, n), dtype=torch.bool)
    if axis == "rows":
        outside[start:stop, :] = False
    else:
        outside[:, start:stop] = False
    if outside.any():
        assert bool((z_hi_full[outside] == sentinel).all().item())


@pytest.mark.parametrize("mode", ["mxfp8_i4lo", "int4_i8lo"])
def test_triton_backend_refused_without_cuda(mode: str) -> None:
    hi_bytes, lo_bytes = bench.SPLIT_FORMAT_BYTES[mode]
    x = torch.randn((4, 8, bench.PAIR_CHANNELS), dtype=torch.bfloat16)
    z_hi = torch.empty((4, 8, hi_bytes), dtype=torch.uint8)
    z_lo = torch.empty((4, 8, lo_bytes), dtype=torch.uint8)
    out = torch.empty_like(x)

    with pytest.raises(RuntimeError, match="CUDA"):
        bench.pack_z_split_band(x, z_hi, z_lo, mode=mode, backend="triton")
    with pytest.raises(RuntimeError, match="CUDA"):
        bench.unpack_z_split_band(z_hi, z_lo, out=out, mode=mode, backend="triton")
    with pytest.raises(RuntimeError, match="CUDA"):
        bench.SplitMantissaPairStream(16, "cpu", band_rows=8, mode=mode, backend="triton")


@pytest.mark.parametrize("mode,expected_bytes", [("mxfp8_i4lo", (132, 72)), ("int4_i8lo", (72, 136))])
def test_split_mantissa_pair_stream_real_pairformer_stack_cpu(
    mode: str,
    expected_bytes: tuple[int, int],
) -> None:
    n, band_rows = 32, 16
    w_blk = bench.build_synthetic_pairformer_block(
        c_z=bench.PAIR_CHANNELS, c_s=64, seed=7, dtype=torch.bfloat16, device="cpu"
    )
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=band_rows, trimul_band_rows=band_rows)

    g = torch.Generator().manual_seed(17)
    z_init = torch.randn((n, n, bench.PAIR_CHANNELS), generator=g, dtype=torch.bfloat16)
    single_in = torch.randn((n, 64), generator=g, dtype=torch.bfloat16)
    seq_mask = torch.ones((n,), dtype=torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.bfloat16)

    z_ctrl, s_ctrl = gpu_stacks.pairformer_iteration(
        w_blk,
        z_init.clone(),
        pair_mask,
        single_in,
        seq_mask,
        policy=policy,
        conventions=AF3_TRUNK_CONVENTIONS,
        inplace=True,
    )

    stream = bench.SplitMantissaPairStream(n, "cpu", band_rows=band_rows, mode=mode, backend="torch")
    try:
        assert isinstance(stream, PairStream)
        assert (stream.n, stream.channels, stream.dtype) == (n, bench.PAIR_CHANNELS, torch.bfloat16)
        assert stream.gpu_z_nbytes == n * n * expected_bytes[0]
        assert stream.host_z_nbytes == n * n * expected_bytes[1]

        stream.write_whole(z_init)
        out_stream, s_out = host_stacks.pairformer_stack(
            [w_blk],
            stream,
            single_in,
            pair_mask,
            seq_mask,
            policy=policy,
            conventions=AF3_TRUNK_CONVENTIONS,
            chained=True,
        )
        assert out_stream is stream
        z_out = stream.whole()
        assert torch.isfinite(z_out).all()
        assert torch.isfinite(s_out).all()

        z_rel = float((z_out.float() - z_ctrl.float()).norm().item()) / float(z_ctrl.float().norm().item())
        s_rel = float((s_out.float() - s_ctrl.float()).norm().item()) / float(s_ctrl.float().norm().item())
        assert z_rel < 0.02, f"{mode} pairformer Z rel_l2={z_rel:.6f}"
        assert s_rel < 0.02, f"{mode} pairformer single rel_l2={s_rel:.6f}"

        # Also exercise band-by-band zero & CPU-tensor initializers without allocating whole BF16 Z on GPU.
        stream.initialize_from_zeros()
        assert torch.equal(stream.whole(), torch.zeros((n, n, bench.PAIR_CHANNELS), dtype=torch.bfloat16))
        z_cpu = (torch.randn((n, n, bench.PAIR_CHANNELS), generator=g, dtype=torch.float32) * 0.5).to(
            torch.bfloat16
        ).contiguous()
        stream.initialize_from_cpu_tensor(z_cpu, band_rows=band_rows)
        z_rec = stream.whole()
        assert torch.isfinite(z_rec).all()
        rec_rel = float((z_rec.float() - z_cpu.float()).norm().item()) / float(z_cpu.float().norm().item())
        assert rec_rel < 0.005, f"{mode} initialize_from_cpu_tensor rel_l2={rec_rel:.6f}"

        with pytest.raises(NotImplementedError):
            stream.blocks([(0, 16, 0, 16)])
    finally:
        stream.close()

    assert stream.closed
    assert stream.lo_grid.closed
    stream.close()  # idempotent
    with pytest.raises(RuntimeError, match="closed"):
        next(iter(stream.read()))


def test_initialize_from_cpu_tensor_validation_and_four_mode_parity() -> None:
    n, band_rows = 32, 16
    g = torch.Generator().manual_seed(314)
    z_init_cpu = (torch.randn((n, n, bench.PAIR_CHANNELS), generator=g, dtype=torch.float32) * 1.2).to(
        torch.bfloat16
    ).contiguous()

    # Input validation on SplitMantissaPairStream.initialize_from_cpu_tensor.
    with bench.SplitMantissaPairStream(n, "cpu", band_rows=band_rows, mode="mxfp8_i4lo", backend="torch") as stream:
        with pytest.raises(ValueError, match="CPU"):
            stream.initialize_from_cpu_tensor(
                torch.empty((n, n, bench.PAIR_CHANNELS), dtype=torch.bfloat16, device="meta")
            )
        with pytest.raises(ValueError, match="bfloat16"):
            stream.initialize_from_cpu_tensor(z_init_cpu.float())
        with pytest.raises(ValueError, match="shape"):
            stream.initialize_from_cpu_tensor(z_init_cpu[:, :-1, :].contiguous())
        with pytest.raises(ValueError, match="contiguous"):
            stream.initialize_from_cpu_tensor(z_init_cpu.transpose(0, 1))

    # Parity across all 4 Part-A modes starting from the exact same z_init_cpu.
    w_blk = bench.build_synthetic_pairformer_block(
        c_z=bench.PAIR_CHANNELS, c_s=64, seed=19, dtype=torch.bfloat16, device="cpu"
    )
    policy = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=band_rows, trimul_band_rows=band_rows)
    single_in = torch.randn((n, 64), generator=g, dtype=torch.bfloat16)
    seq_mask = torch.ones((n,), dtype=torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.bfloat16)

    # Direct single-block outputs across all 4 representations.
    z_res = torch.empty((n, n, bench.PAIR_CHANNELS), dtype=torch.bfloat16)
    for start, stop in bench.band_bounds(n, band_rows):
        z_res[start:stop].copy_(z_init_cpu[start:stop])
    z_res, s_res = gpu_stacks.pairformer_iteration(
        w_blk, z_res, pair_mask, single_in, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS, inplace=True
    )

    host_grid = bench.HostGrid(n, bench.PAIR_CHANNELS, torch.bfloat16, pin=False)
    try:
        assert host_grid.layout == "rows"
        host_grid.data.view(n, n, bench.PAIR_CHANNELS).copy_(z_init_cpu)
        h_stream = PairStream(host_grid, "cpu", band_rows=band_rows)
        _, s_host = host_stacks.pairformer_stack(
            [w_blk], h_stream, single_in, pair_mask, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
            chained=True,
        )
        z_host = h_stream.whole()
    finally:
        host_grid.close()
    assert host_grid.closed
    assert torch.equal(z_host, z_res)
    assert torch.equal(s_host, s_res)

    for mode in ("mxfp8_i4lo", "int4_i8lo"):
        with bench.SplitMantissaPairStream(n, "cpu", band_rows=band_rows, mode=mode, backend="torch") as s_stream:
            s_stream.initialize_from_cpu_tensor(z_init_cpu, band_rows=band_rows)
            _, s_split = host_stacks.pairformer_stack(
                [w_blk], s_stream, single_in, pair_mask, seq_mask, policy=policy,
                conventions=AF3_TRUNK_CONVENTIONS, chained=True,
            )
            z_split = s_stream.whole()
        z_rel = float((z_split.float() - z_res.float()).norm().item()) / float(z_res.float().norm().item())
        s_rel = float((s_split.float() - s_res.float()).norm().item()) / float(s_res.float().norm().item())
        assert z_rel < 0.02, f"{mode} z_rel={z_rel:.6f}"
        assert s_rel < 0.02, f"{mode} s_rel={s_rel:.6f}"

    # Also exercise _run_trunk_mode on CPU across all 4 modes from z_init_cpu.
    for mode in bench.TRUNK_MODES:
        rec = bench._run_trunk_mode(
            w_blk,
            n=n,
            mode=mode,
            z_init_cpu=z_init_cpu,
            single_in=single_in,
            pair_mask=pair_mask,
            seq_mask=seq_mask,
            policy=policy,
            repeats=2,
            device=torch.device("cpu"),
        )
        assert rec["status"] == "ok"
        assert rec["out_finite"] is True
        assert rec["repeats"] == 2
        assert rec["n"] == n


def test_build_real_trunk_inputs_and_part_a_metadata_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from src.models.af3.evoformer import EvoformerEmbedding

    n = 32
    orig_bucket = 32
    n_valid = 28
    fake_batch_file = tmp_path / "fake_L1.pkl.zst"
    fake_batch_file.write_bytes(b"placeholder")

    g = torch.Generator().manual_seed(77)
    expected_z = (torch.randn((n, n, bench.PAIR_CHANNELS), generator=g, dtype=torch.float32) * 0.8).to(
        torch.bfloat16
    ).contiguous()
    expected_single = torch.randn((n, 64), generator=g, dtype=torch.bfloat16)
    seq_mask_np = np.zeros((n,), dtype=np.bool_)
    seq_mask_np[:n_valid] = True

    monkeypatch.setattr(
        bench,
        "load_af3_batch",
        lambda path: {
            "batch": {
                "seq_mask": seq_mask_np,
                "msa_mask": np.ones((4, n), dtype=np.bool_),
            }
        },
    )
    monkeypatch.setattr(bench, "template_channels", lambda scope: 16)

    created_grids: list[bench.HostGrid] = []
    real_host_grid = bench.HostGrid

    def _tracking_host_grid(*args, **kwargs):
        grid = real_host_grid(*args, **kwargs)
        created_grids.append(grid)
        return grid

    monkeypatch.setattr(bench, "HostGrid", _tracking_host_grid)

    class _FakeScope:
        def child(self, name: str):
            return self

    class _FakeModel:
        config = SimpleNamespace(
            seq_channel=64,
            pair_channel=bench.PAIR_CHANNELS,
            num_msa=4,
            max_relative_idx=32,
            max_relative_chain=2,
        )
        evoformer_scope = _FakeScope()
        trunk_ops = object()

        def atom_gathers(self, batch):
            return None

        def create_target_feat(self, batch, gathers):
            return torch.zeros((n, 447), dtype=torch.bfloat16)

    # 1. Error path: ensure BOTH template_grid and init_grid are closed on exception.
    def _failing_evo_embed(*args, **kwargs):
        raise RuntimeError("injected embedding failure")

    monkeypatch.setattr(bench, "evoformer_embedding", _failing_evo_embed)
    with pytest.raises(RuntimeError, match="injected embedding failure"):
        bench._build_real_trunk_inputs(
            _FakeModel(),
            batch_path=fake_batch_file,
            target_n=n,
            seed=1,
            device=torch.device("cpu"),
        )
    assert len(created_grids) == 2
    assert all(grid.closed for grid in created_grids)
    created_grids.clear()

    # 2. Success path: verify zero-copy released z_init_cpu and closed grids.
    def _ok_evo_embed(scope, batch, prev, target_feat, *, host_grid, template_grid, **kwargs):
        assert prev["pair"] is None
        assert tuple(prev["single"].shape) == (n, 64)
        assert not host_grid.closed and not template_grid.closed
        host_grid.data.view(n, n, bench.PAIR_CHANNELS).copy_(expected_z)
        sm = batch["seq_mask"].to(torch.bfloat16)
        pm = (batch["seq_mask"][:, None] & batch["seq_mask"][None, :]).to(torch.bfloat16)
        return EvoformerEmbedding(
            pair=PairStream(host_grid, torch.device("cpu"), band_rows=16),
            single=expected_single,
            pair_mask=pm,
            seq_mask=sm,
        )

    monkeypatch.setattr(bench, "evoformer_embedding", _ok_evo_embed)
    z_cpu, s_in, pm, sm, ob, nv, evo_s = bench._build_real_trunk_inputs(
        _FakeModel(),
        batch_path=fake_batch_file,
        target_n=n,
        seed=1,
        device=torch.device("cpu"),
    )
    assert (ob, nv) == (orig_bucket, n_valid)
    assert evo_s >= 0.0
    assert z_cpu.device.type == "cpu" and z_cpu.dtype == torch.bfloat16 and z_cpu.is_contiguous()
    assert torch.equal(z_cpu, expected_z)
    assert torch.equal(s_in, expected_single)
    assert tuple(pm.shape) == (n, n) and tuple(sm.shape) == (n,)
    assert len(created_grids) == 2 and all(grid.closed for grid in created_grids)

    # 3. End-to-end run_part_a_trunk metadata + JSON output on CPU with patched real target.
    monkeypatch.setattr(bench, "HostGrid", real_host_grid)
    w_blk = bench.build_synthetic_pairformer_block(
        c_z=bench.PAIR_CHANNELS, c_s=64, seed=5, dtype=torch.bfloat16, device="cpu"
    )
    monkeypatch.setattr(bench, "Model", lambda *a, **kw: _FakeModel())
    monkeypatch.setattr(bench, "ParamScope", lambda *a, **kw: None)
    monkeypatch.setattr(bench, "pairformer_block", lambda *a, **kw: w_blk)
    monkeypatch.setattr(
        bench,
        "LONG_TARGETS",
        {"2k": bench.LongTargetSpec(key="2k", name="L1", path=fake_batch_file.name, target_n=n)},
    )

    out_json = tmp_path / "part_a_real_inputs.json"
    payload: dict[str, object] = {}
    bench.run_part_a_trunk(
        params=object(),
        data_dir=tmp_path,
        target_keys=["2k"],
        repeats=1,
        band_rows=16,
        trimul_band_rows=16,
        seed=1,
        device=torch.device("cpu"),
        payload=payload,
        out_json=out_json,
        backend="torch",
    )

    written = json.loads(out_json.read_text(encoding="utf-8"))
    rec = written["part_a_trunk"][str(n)]
    assert rec["n"] == n
    assert rec["target_key"] == "2k"
    assert rec["name"] == "L1"
    assert rec["batch_path"] == str(fake_batch_file)
    assert rec["orig_bucket"] == orig_bucket
    assert rec["n_valid"] == n_valid
    assert rec["target_n"] == n
    assert rec["input_source"] == "real_evoformer_embedding"
    assert rec["evoformer_embed_s"] >= 0.0
    for mode in bench.TRUNK_MODES:
        m = rec["modes"][mode]
        assert m["status"] == "ok"
        assert m["out_finite"] is True
        assert m["repeats"] == 1
        assert "speedup_vs_bf16_host_offload_x" in m
        assert "speedup_vs_bf16_resident_x" in m


def _minimal_bucket_arrays(bucket: int, n_valid: int) -> dict[str, np.ndarray]:
    tok, atoms, subsets, bonds = bucket_sizes(bucket)
    seq_mask = np.zeros((tok,), dtype=np.bool_)
    seq_mask[:n_valid] = True
    return {
        "seq_mask": seq_mask,
        "token_index": np.arange(tok, dtype=np.int32),
        "pred_dense_atom_mask": np.ones((tok, 24), dtype=np.bool_),
        "flat_atom_feat": np.ones((atoms, 3), dtype=np.float32),
        "subset_mask": np.ones((subsets,), dtype=np.bool_),
        "bond_idx": np.zeros((bonds, 2), dtype=np.int32),
        "tokens_to_queries:input_shape": np.array([tok], dtype=np.int64),
        "other_gather:input_shape": np.array([n_valid], dtype=np.int64),
    }


def test_long_targets_catalog_and_pad_helper() -> None:
    assert tuple(bench.LONG_TARGETS.keys()) == ("2k", "4k", "8k", "10k")
    assert [(k, bench.LONG_TARGETS[k].name, bench.LONG_TARGETS[k].target_n) for k in bench.LONG_TARGETS] == [
        ("2k", "L1", 2048),
        ("4k", "9rvy", 4096),
        ("8k", "9Z6Z", 8192),
        ("10k", "9QX1", 10240),
    ]

    # Identity buckets (2048, 4096) leave draws empty.
    arr_2k = _minimal_bucket_arrays(2048, 1872)
    padded_2k, orig_2k, valid_2k, draws_2k = bench.prepare_target_batch(arr_2k, 2048)
    assert (orig_2k, valid_2k) == (2048, 1872)
    assert draws_2k == {}
    assert padded_2k["seq_mask"].shape == (2048,)

    # Real long-input padding transitions: 9Z6Z (7560 -> 8192) and 9QX1 (9694 -> 10240).
    for orig_b, target_n in ((7560, 8192), (9694, 10240)):
        arr = _minimal_bucket_arrays(orig_b, orig_b)
        padded, orig_out, valid_out, draws = bench.prepare_target_batch(arr, target_n)
        assert (orig_out, valid_out) == (orig_b, orig_b)
        assert draws == {"draw_tokens": orig_b}
        exp_tok, exp_atoms, exp_sub, exp_bonds = bucket_sizes(target_n)
        assert padded["seq_mask"].shape == (exp_tok,)
        assert int(padded["seq_mask"].sum()) == orig_b
        assert not bool(padded["seq_mask"][orig_b:].any())
        assert padded["flat_atom_feat"].shape == (exp_atoms, 3)
        assert padded["subset_mask"].shape == (exp_sub,)
        assert padded["bond_idx"].shape == (exp_bonds, 2)
        assert int(padded["tokens_to_queries:input_shape"][0]) == target_n
        assert int(padded["other_gather:input_shape"][0]) == orig_b

    # Shrinking must fail clearly.
    with pytest.raises(ValueError, match="smaller bucket"):
        bench.prepare_target_batch(_minimal_bucket_arrays(4096, 3708), 2048)


def test_paired_coordinate_rmsd_direct_and_kabsch() -> None:
    g = torch.Generator().manual_seed(55)
    ref = torch.randn((2, 64, 3), generator=g, dtype=torch.float32) * 10.0
    # Apply an exact proper 90-deg rotation around Z + translation [3, -2, 5].
    rot = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
    shift = torch.tensor([3.0, -2.0, 5.0], dtype=torch.float32)
    arm = ref @ rot + shift
    res = bench.compute_paired_coordinate_rmsd(arm, ref)
    assert res["direct_mean_a"] > 5.0
    assert math.isclose(res["kabsch_mean_a"], 0.0, abs_tol=1e-4)


def test_cli_dry_run_writes_valid_json(tmp_path: Path) -> None:
    out_json = tmp_path / "dry_run.json"
    rc = bench.main([
        "--mode", "dry-run",
        "--part", "all",
        "--targets", "2k,4k,8k,10k",
        "--out-json", str(out_json),
    ])
    assert rc == 0
    assert out_json.is_file()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["mode"] == "dry-run"
    assert data["benchmark"] == "long_input_split_mantissa_scaling"
    assert data["dry_run"]["trunk_input_source"] == "real_evoformer_embedding"
    assert "trunk_sizes" not in data["dry_run"]
    checks = data["dry_run"]["split_mantissa_cpu_checks"]
    for mode, (hi_b, lo_b) in (("mxfp8_i4lo", (132, 72)), ("int4_i8lo", (72, 136))):
        c = checks[mode]
        assert c["z_finite"] is True
        assert c["single_finite"] is True
        assert c["closed_after_cleanup"] is True
        assert (c["gpu_bytes_per_pair"], c["host_bytes_per_pair"]) == (hi_b, lo_b)
        assert c["z_rel_l2_vs_bf16"] < 0.02
    assert set(data["dry_run"]["target_catalog"].keys()) == {"2k", "4k", "8k", "10k"}

    # Verify the dead --trunk-sizes CLI option has been removed.
    with pytest.raises(SystemExit) as exc_info:
        bench.main(["--mode", "dry-run", "--trunk-sizes", "2048", "--out-json", str(out_json)])
    assert exc_info.value.code == 2
