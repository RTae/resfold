"""Unit tests for Gate 100: Concept 2 TriMul Gate L2 Audit and Anchor-Seeded Online Tile-Skip Attention."""

from __future__ import annotations

import torch

from benchmarks.accuracy import gate100_sparse_trimul_and_l3 as gate100


def test_gate100_stage_check_passes() -> None:
    res = gate100.run_stage_check()
    assert res["status"] == "PASS"
    assert res["online_skip_exact_max_diff"] < 1e-5
    assert res["online_skip_tau8_frac"] > 0.50


def test_gate100_online_skip_additive_mask_and_sink_dedup() -> None:
    """Verify additive mask mode (Boltz-2) and exact sink/diag deduplication when k_sink == k_diag vs !=."""
    torch.manual_seed(200)
    b_sz, h_cnt, n_val, d = 3, 2, 70, 16  # tail block 70 % 32 == 6
    scale = d**-0.5
    q = torch.randn((b_sz, h_cnt, n_val, d)) * 0.3
    k = torch.randn((b_sz, h_cnt, n_val, d)) * 0.3
    v = torch.randn((b_sz, h_cnt, n_val, d))
    bias = torch.randn((b_sz, h_cnt, n_val, n_val)) * 0.5
    km = torch.ones((b_sz, n_val), dtype=torch.bool)
    km[:, 66:] = False

    s_ref = torch.einsum("bhqd,bhkd->bhqk", q, k) * scale + bias
    s_ref = s_ref - 1e6 * (1.0 - km[:, None, None, :].float())
    p_ref = torch.softmax(s_ref - s_ref.max(dim=-1, keepdim=True).values, dim=-1)
    o_ref = torch.einsum("bhqk,bhkd->bhqd", p_ref, v)

    for roff in (-1, 0, 32):
        o_got, sk, tot = gate100.ref_online_skip_attention(
            q, k, v, bias=bias, key_mask=km, scale=scale, mask_mode="additive",
            mask_value=1e6, tau=1e6, row_offset=roff,
        )
        assert sk == 0 and tot == b_sz * h_cnt * ((n_val + 15) // 16) * ((n_val + 31) // 32)
        assert float((o_got - o_ref).abs().max().item()) < 1e-5


def test_gate100_af3_flash_self_attention_patch_shape_and_dtype() -> None:
    """Guard against the AF3 diffusion [B, N, H*D] return shape and FP32/BF16 v-dtype cast."""
    from src.ops import attention as attention_ops

    torch.manual_seed(300)
    b, t, h, d = 1, 36, 4, 16
    q = torch.randn((b, t, h, d), dtype=torch.float32)
    k = torch.randn((b, t, h, d), dtype=torch.float32)
    v = torch.randn((b, t, h, d), dtype=torch.bfloat16)
    mask = torch.ones((b, t), dtype=torch.float32)
    pair_logits = torch.randn((h, t, t), dtype=torch.bfloat16)

    with gate100.patch_gate100_online_skip("af3", tau=1e6, device=torch.device("cpu")) as st:
        st["in_diff_transformer"] = True
        out = attention_ops.flash_self_attention(q, k, v, mask, pair_logits, "torch", mask_mode="additive")
        assert tuple(out.shape) == (b, t, h * d)
        assert out.dtype == torch.bfloat16
        assert int(st["diff_cnt"][1].item()) > 0


def test_gate100c_per_channel_trimul_sparsity() -> None:
    """Verify per-channel TriMul sparsity audit (N:M 2:4, k-col, whole-channel, per-row B=1/16/32)."""
    from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

    torch.manual_seed(400)
    n_p, c_dim = 64, 16
    act = torch.randn((n_p, n_p, c_dim)) * 0.3
    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c_dim), ln_offset=torch.zeros(c_dim),
        w_projection=torch.randn(c_dim, 2 * c_dim) * 0.2,
        w_gate=torch.randn(c_dim, 2 * c_dim) * 0.2,
        center_scale=torch.ones(c_dim), center_offset=torch.zeros(c_dim),
        w_output=torch.randn(c_dim, c_dim) * 0.2,
        w_gating=torch.randn(c_dim, c_dim) * 0.2,
    )
    res = gate100.evaluate_trimul_per_channel_sparsity(
        act, w_tm, torch.arange(60), torch.arange(0, 60, 4), torch.arange(0, 60, 4),
        outgoing=True, fast_variance=True,
    )
    assert "2_4_left_only" in res["nm_structured"]
    assert "50" in res["per_channel_kcol"] and "70" in res["per_row_b1"]


def test_gate100_casespec_signature() -> None:
    """Guard against missing required fields (e.g. pdb_id) when building CaseSpec in worker_l3."""
    from pathlib import Path

    from benchmarks.run import resfold_benchmark as bench_driver

    spec = bench_driver.CaseSpec(
        name="4k_10fd",
        pdb_id="10FD",
        tokens=3802,
        case_dir=Path("/tmp"),
        fold_input=None,
        reference_cif=None,
        af3_batch=Path("/tmp/a.pkl.zst"),
        boltz2_batch=None,
        openfold3_batch=None,
    )
    assert spec.pdb_id == "10FD" and spec.batch_for("af3") == Path("/tmp/a.pkl.zst")


def test_gate100_boltz2_attention_pair_bias_patch_matches_reference() -> None:
    """Guard Boltz-2 diffusion token_transformer attention_pair_bias patch (shape, multiplicity, dtype, parity)."""
    from src.models.boltz2 import atom_attention as boltz2_atom
    from src.models.checkpoint import Params

    torch.manual_seed(500)
    b_in, mult, n_tok, heads, head_dim = 1, 3, 38, 4, 16
    width = heads * head_dim
    batch = b_in * mult
    s = torch.randn((batch, n_tok, width), dtype=torch.float32) * 0.2
    bias = torch.randn((b_in, n_tok, n_tok, heads), dtype=torch.bfloat16) * 0.5
    key_mask = torch.ones((batch, n_tok), dtype=torch.float32)
    key_mask[:, -3:] = 0.0

    weights = {
        "proj_q.weight": torch.randn((width, width), dtype=torch.float32) * 0.1,
        "proj_q.bias": torch.randn((width,), dtype=torch.float32) * 0.05,
        "proj_k.weight": torch.randn((width, width), dtype=torch.float32) * 0.1,
        "proj_v.weight": torch.randn((width, width), dtype=torch.float32) * 0.1,
        "proj_g.weight": torch.randn((width, width), dtype=torch.float32) * 0.1,
        "proj_o.weight": torch.randn((width, width), dtype=torch.float32) * 0.1,
    }
    scope = Params(weights, {}).scope("")
    ref = boltz2_atom.attention_pair_bias(scope, s, bias, key_mask, s, num_heads=heads, multiplicity=mult)

    with gate100.patch_gate100_online_skip("boltz2", tau=1e6, device=torch.device("cpu")) as st:
        st["in_diff_transformer"] = True
        got = boltz2_atom.attention_pair_bias(scope, s, bias, key_mask, s, num_heads=heads, multiplicity=mult)
        assert tuple(got.shape) == (batch, n_tok, width)
        assert got.dtype == ref.dtype
        assert int(st["diff_cnt"][1].item()) > 0
        assert float((got - ref).abs().max().item()) < 1e-4


def test_gate100_worker_l3_and_score_l3_end_to_end(tmp_path, monkeypatch) -> None:
    """End-to-end mocked check of _run_worker_l3 -> write_predicted_structures -> record.json -> run_stage_score_l3."""
    import inspect
    import json
    from pathlib import Path

    from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70
    from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
    from benchmarks.run import resfold_benchmark as bench_driver
    from benchmarks.run import resfold_e2e as e2e_driver

    cell_dir = tmp_path / "l3_folds" / "af3" / "online_skip_tau8" / "4k_10fd" / "seed-1"
    ctrl_dir = tmp_path / "ctrl_folds"
    ctrl_cell = ctrl_dir / "af3" / "control_bf16" / "4k_10fd" / "seed-1"
    ctrl_struct = ctrl_cell / "structures" / "4k_10fd"
    ctrl_struct.mkdir(parents=True, exist_ok=True)
    (ctrl_cell / "record.json").write_text(
        json.dumps({
            "schema_version": bench_driver.SCHEMA_VERSION,
            "model": "af3",
            "arm": "control_bf16",
            "gate79_arm": "ctrl_bf16",
            "status": "fit",
            "case": "4k_10fd",
            "pdb_id": "10FD",
            "tokens": 64,
            "seed": 1,
            "structures": {"structure_root": str(ctrl_struct), "top_sample": 0, "ranking_score": 0.88},
        }),
        encoding="utf-8",
    )
    (ctrl_cell / "status.json").write_text(json.dumps({"status": "fit", "arm": "ctrl_bf16"}), encoding="utf-8")

    fake_batch_path = tmp_path / "batch.pkl.zst"
    fake_batch_path.write_bytes(b"")
    fake_ref_cif = tmp_path / "ref.cif"
    fake_ref_cif.write_text("data_ref\n", encoding="utf-8")

    real_write_sig = inspect.signature(bench_driver.write_predicted_structures)
    write_calls: list[dict[str, object]] = []

    def _fake_write_predicted_structures(**kwargs):
        # Strictly verify keyword names against the real resfold_benchmark.write_predicted_structures signature.
        real_write_sig.bind(**kwargs)
        write_calls.append(kwargs)
        sroot = Path(kwargs["structures_dir"]) / str(kwargs["case_name"])
        sroot.mkdir(parents=True, exist_ok=True)
        return {
            "structure_root": str(sroot),
            "top_sample": 0,
            "ranking_score": 0.87,
            "real_atoms": 512,
        }

    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda m, w: tmp_path / "w.pt")
    monkeypatch.setattr(e2e_driver, "_load_model_params", lambda ns, dev, wp: ({}, {}))
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda m, bp, dev: ({"seq_mask": torch.ones(64)}, 64, {}))
    monkeypatch.setattr(gate79, "_run_fold_forward", lambda *a, **kw: {"coords": torch.zeros((5, 512, 3))})
    monkeypatch.setattr(e2e_driver, "_extract_coords", lambda m, out: out["coords"])
    monkeypatch.setattr(bench_driver, "write_predicted_structures", _fake_write_predicted_structures)

    args_w = gate100.parse_args([
        "--stage", "worker_l3",
        "--worker-model", "af3",
        "--worker-arm", "online_skip_tau8",
        "--worker-case", "4k_10fd",
        "--worker-pdb-id", "10FD",
        "--worker-tokens", "64",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(cell_dir),
        "--worker-ref-cif", str(fake_ref_cif),
        "--device", "cpu",
        "--backend", "torch",
        "--seed", "1",
        "--samples", "5",
        "--steps", "200",
        "--recycles", "10",
    ])
    rc = gate100._run_worker_l3(args_w)
    assert rc == 0
    assert len(write_calls) == 1
    rec = json.loads((cell_dir / "record.json").read_text(encoding="utf-8"))
    st = json.loads((cell_dir / "status.json").read_text(encoding="utf-8"))
    assert rec["status"] == "fit" and rec["arm"] == "online_skip_tau8" and rec["pdb_id"] == "10FD"
    assert rec["structures"]["real_atoms"] == 512 and rec["coords_finite"] is True
    assert st == {"status": "fit", "arm": "online_skip_tau8"}

    # Verify --resume short-circuits without re-running write_predicted_structures.
    args_w_resume = gate100.parse_args([
        "--stage", "worker_l3",
        "--worker-model", "af3",
        "--worker-arm", "online_skip_tau8",
        "--worker-case", "4k_10fd",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(cell_dir),
        "--device", "cpu",
        "--resume",
    ])
    assert gate100._run_worker_l3(args_w_resume) == 0
    assert len(write_calls) == 1

    # Verify run_stage_score_l3 reads our record + ctrl_bf16 and writes gate100b_summary.json + gate100b_report.md.
    fake_case = bench_driver.CaseSpec(
        name="4k_10fd",
        pdb_id="10FD",
        tokens=64,
        case_dir=tmp_path,
        af3_batch=fake_batch_path,
        boltz2_batch=None,
        openfold3_batch=None,
        reference_cif=fake_ref_cif,
        fold_input=None,
    )
    monkeypatch.setattr(gate79, "discover_cases_multi_root", lambda root, names: [fake_case])

    def _fake_score_and_aggregate(*, out_dir, models, arms, cases, seeds, **kw):
        rows = []
        for arm in arms:
            rows.append({
                "model": "af3",
                "arm": arm,
                "case": "4k_10fd",
                "seed": 1,
                "status": "fit",
                "tm_score": 0.90 if arm == "control_bf16" else 0.895,
                "lddt": 0.86 if arm == "control_bf16" else 0.858,
                "clashes": 10 if arm == "control_bf16" else 11,
                "bond_outlier_pct": 0.1,
                "angle_outlier_pct": 0.2,
                "geometry_status": "ok",
            })
        return {"rows": rows}

    monkeypatch.setattr(bench_driver, "_score_and_aggregate", _fake_score_and_aggregate)
    monkeypatch.setattr(gate70, "augment_rows_with_records_and_dockq", lambda rows, **kw: rows)

    args_s = gate100.parse_args([
        "--stage", "score_l3",
        "--out", str(tmp_path),
        "--folds-dir", str(tmp_path / "l3_folds"),
        "--ctrl-folds-dir", str(ctrl_dir),
        "--models", "af3",
        "--arms", "online_skip_tau8",
        "--case", "4k_10fd",
        "--seed", "1",
    ])
    doc = gate100.run_stage_score_l3(args_s)
    assert doc["gate"] == "gate100b_score"
    assert "af3/online_skip_tau8" in doc["skip_telemetry"]
    assert (tmp_path / "gate100b_summary.json").is_file()
    report_txt = (tmp_path / "gate100b_report.md").read_text(encoding="utf-8")
    assert "Hardware 16x32 Online Tile-Skip Telemetry" in report_txt
    assert "af3/online_skip_tau8" in report_txt



