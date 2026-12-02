"""Gate 50-B: End-to-End Blackwell MX Level-3 Verification (4 Real Complexes, Real SM120 MXFP8 TriAttn Kernel).

Runs paired full-model AF3 folds across 4 real biomolecular complexes (7NU0 N=918, R2 N~1k, L1 N=1,872, L2 N~2k;
11 trunk passes, 5 diffusion samples x 200 steps, seed 1, US-align TM + OpenStructure lDDT + pinned CCP4 monlib)
using the REAL Blackwell SM120 Triton tl.dot_scaled MXFP8 TriAttn kernel from ``gate50_sm120_mx_triattn.py``
(zero src/ edits):

  - control_bf16             : Exact untouched FastPolicy(BF16) control.
  - trunk_mx_only            : Trunk p1..p8 real SM120 MXFP8 TriAttn (1B u8_max B) + NVFP4 TriMul (clean Z, p0/p9/p10 BF16) + BF16 Diffusion.
  - full_blackwell_mx_dense  : trunk_mx_only + Diffusion NVFP4 (t_hat > 16.0 A, 66% steps, AdaLN K=384 exact BF16).
  - full_blackwell_mx_prune50: full_blackwell_mx_dense + 50% coarse-pass TriAttn tile skip during p1..p8.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    TARGET_SPECS as BASE_TARGET_SPECS,
)
from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    Gate45Arm,
    _fold_and_score_arm,
    quantized_triangle_multiplication,
)
from benchmarks.accuracy.gate49_blackwell_mx_probe import (  # noqa: E402
    DIFF_MIN_K,
    Gate49Arm,
    _patch_diffusion_mx,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate50_sm120_mx_triattn import (  # noqa: E402
    build_tile_mask_from_u8_bias,
    mx8_flash_attention,
    quant_bias_u8_max_gpu,
)
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

TARGET_SPECS: dict[str, dict[str, str]] = {
    **BASE_TARGET_SPECS,
    "R2": {
        "name": "8e90-assembly1",
        "bundle": "run/accuracy_20260924/features/R2",
        "batch_tpl": "8e90-assembly1_seed-{seed}_batch.pkl.zst",
        "fold_input": "run/accuracy_20260924/inputs/R2.json",
        "targets_tsv": "run/accuracy_20260924/targets.tsv",
    },
    "L2": {
        "name": "7vo1-assembly1",
        "bundle": "run/accuracy_long_20260924/features/L2",
        "batch_tpl": "7vo1-assembly1_seed-{seed}_batch.pkl.zst",
        "fold_input": "run/accuracy_long_20260924/inputs/L2.json",
        "targets_tsv": "run/accuracy_long_20260924/targets.tsv",
    },
}


@dataclass(frozen=True)
class Gate50Arm:
    name: str
    trunk_mx_passes: tuple[int, ...] = ()
    triattn_keep_frac: float = 1.0
    diff_nvfp4_min_sigma: float | None = None

    def as_diff_arm(self) -> Gate49Arm:
        sched = () if self.diff_nvfp4_min_sigma is None else ((self.diff_nvfp4_min_sigma, "nvfp4_1x16"),)
        return Gate49Arm(name=self.name, kind="diff_mx" if sched else "control", diff_schedule=sched, diff_min_k=DIFF_MIN_K)


GATE50_ARMS: dict[str, Gate50Arm] = {
    "control_bf16": Gate50Arm(name="control_bf16"),
    "trunk_mx_only": Gate50Arm(
        name="trunk_mx_only",
        trunk_mx_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        triattn_keep_frac=1.0,
        diff_nvfp4_min_sigma=None,
    ),
    "full_blackwell_mx_dense": Gate50Arm(
        name="full_blackwell_mx_dense",
        trunk_mx_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        triattn_keep_frac=1.0,
        diff_nvfp4_min_sigma=16.0,
    ),
    "full_blackwell_mx_prune50": Gate50Arm(
        name="full_blackwell_mx_prune50",
        trunk_mx_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        triattn_keep_frac=0.50,
        diff_nvfp4_min_sigma=16.0,
    ),
}


def real_sm120_mx8_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    transpose: bool,
    policy: FastPolicy,
    conventions,
    seq_mask: torch.Tensor,
    n_valid: int,
    keep_frac: float = 1.0,
    qk_dot_scaled: bool = True,
) -> torch.Tensor:
    """Real Blackwell SM120 MXFP8 (tl.dot_scaled) TriAttn with 1B u8_max bias B and optional tile skip."""
    n = act.shape[0]
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=act.dtype,
        backend=policy.backend,
        **conventions.triangle_attention(),
    )
    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    key_mask = attn.key_mask
    if transpose and not attn.key_mask_swapped:
        key_mask = key_mask.transpose(0, 1).contiguous()
    use_bias = bias.transpose(-1, -2).contiguous() if (transpose and not attn.bias_from_untransposed) else bias

    packed_bias = quant_bias_u8_max_gpu(use_bias, valid_k=seq_mask)
    del bias, use_bias
    active_k = None
    if keep_frac < 1.0:
        active_k, _ = build_tile_mask_from_u8_bias(packed_bias, n_valid=n_valid, keep_frac=keep_frac, tile_size=64)

    for r0 in range(0, n, policy.band_rows):
        band = min(policy.band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]

        def by_head(t: torch.Tensor) -> torch.Tensor:
            t = t.unflatten(-1, (heads, dim))
            return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

        proj = layer_norm_linear(
            rows,
            attn.w.norm_scale,
            attn.w.norm_offset,
            attn.w_qkvg,
            fast_variance=attn.fast_variance,
            backend=attn.backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        o_bh = mx8_flash_attention(
            by_head(q),
            by_head(k),
            by_head(v),
            packed_bias,
            key_mask[r0 : r0 + band],
            active_k=active_k,
            rows=3,
            batch_group=8,
            qk_dot_scaled=qk_dot_scaled,
        )
        if transpose:
            out = o_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
        else:
            out = o_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        gated_projection(out, gate, attn.w_out, residual=rows, out=rows, backend=attn.backend)
        del proj, q, k, v, gate, o_bh, out

    del packed_bias, active_k
    return act


def _build_gate50_trunk_ops(
    base_ops,
    fast_pol: FastPolicy,
    arm: Gate50Arm,
    valid_2d: torch.Tensor,
    seq_mask: torch.Tensor,
    n_valid: int,
    delta_log: list[dict],
    *,
    qk_dot_scaled: bool,
):
    pass_counter = {"idx": 0}
    prev_z_holder: dict[str, torch.Tensor | None] = {"z": None}

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1
        is_mx_pass = pidx in arm.trunk_mx_passes

        if not is_mx_pass:
            pair_out, single_out = base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
            mode_label = "bf16_polish_cleanZ" if (arm.trunk_mx_passes and pidx > 0) else "bf16_exact"
        else:
            mode_label = f"sm120_mx8_u8b_keep{int(round(arm.triattn_keep_frac * 100))}"
            blocks = [
                pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
                for layer_idx in _layers(p_params, scope, num_layers)
            ]
            pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
            single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)
            for w_blk in blocks:
                pw = w_blk.pair
                quantized_triangle_multiplication(
                    pair_w,
                    pair_mask,
                    pw.triangle_multiplication_outgoing,
                    outgoing=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    fmt="nvfp4_1x16",
                )
                quantized_triangle_multiplication(
                    pair_w,
                    pair_mask,
                    pw.triangle_multiplication_incoming,
                    outgoing=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    fmt="nvfp4_1x16",
                )
                real_sm120_mx8_triangle_attention(
                    pair_w,
                    pair_mask,
                    pw.triangle_attention_starting,
                    transpose=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    seq_mask=seq_mask,
                    n_valid=n_valid,
                    keep_frac=arm.triattn_keep_frac,
                    qk_dot_scaled=qk_dot_scaled,
                )
                real_sm120_mx8_triangle_attention(
                    pair_w,
                    pair_mask,
                    pw.triangle_attention_ending,
                    transpose=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    seq_mask=seq_mask,
                    n_valid=n_valid,
                    keep_frac=arm.triattn_keep_frac,
                    qk_dot_scaled=qk_dot_scaled,
                )
                gpu.transition(pw.pair_transition, pair_w, fast_pol, AF3_TRUNK_CONVENTIONS)
                pair_logits = gpu._single_pair_logits(w_blk, pair_w, fast_pol, AF3_TRUNK_CONVENTIONS)
                single_w = gpu.single_attention(
                    w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
                )
                del pair_logits
                single_w = gpu.transition(
                    w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS, update_mask=s_mask
                )
            pair_out, single_out = pair_w, single_w

        z_cur = pair_out.float() * valid_2d[:, :, None].float()
        prev = prev_z_holder["z"]
        delta_val = (
            None
            if prev is None
            else round(float((z_cur - prev).norm().item() / z_cur.norm().clamp_min(1e-12).item()), 5)
        )
        prev_z_holder["z"] = z_cur.detach().clone()
        delta_log.append({"pass": pidx, "mode": mode_label, "delta_p": delta_val})
        return pair_out, single_out

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


def _select_qk_dot_scaled(device: torch.device) -> bool:
    """Probe whether Triton tl.dot_scaled supports D=32 QK directly on this GPU; else use exact FP8 QK + dot_scaled PV."""
    q = torch.randn((3, 4, 64, 32), device=device, dtype=torch.bfloat16) * 0.5
    b = torch.randn((4, 64, 64), device=device, dtype=torch.bfloat16)
    pb = quant_bias_u8_max_gpu(b)
    for qk_ds in (True, False):
        try:
            o = mx8_flash_attention(q, q, q, pb, rows=3, qk_dot_scaled=qk_ds)
            torch.cuda.synchronize()
            if torch.isfinite(o).all():
                return qk_ds
        except Exception:
            continue
    raise RuntimeError("SM120 MXFP8 TriAttn kernel failed to compile in both QK modes")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument(
        "--monlib",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"),
    )
    ap.add_argument(
        "--monlib-sha256",
        default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c",
    )
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--targets", type=str, default="7NU0,R2,L1,L2")
    ap.add_argument("--arms", type=str, default=",".join(GATE50_ARMS.keys()))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.replace(":", ",").split(",") if x.strip()]
    for t in target_list:
        if t not in TARGET_SPECS:
            raise ValueError(f"unknown target {t!r}; choices: {sorted(TARGET_SPECS)}")
    for a in arm_list:
        if a not in GATE50_ARMS:
            raise ValueError(f"unknown arm {a!r}; choices: {sorted(GATE50_ARMS)}")

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "gate": "gate50b_full_blackwell_mx",
            "mode": "dry-run",
            "commit": commit,
            "targets": target_list,
            "arms": arm_list,
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 50-B dry-run] ok targets={target_list} arms={arm_list}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    qk_dot_scaled = _select_qk_dot_scaled(device)
    print(f"[Gate 50-B] SM120 MXFP8 TriAttn selected qk_dot_scaled={qk_dot_scaled}", flush=True)

    payload: dict = {
        "gate": "gate50b_full_blackwell_mx",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "qk_dot_scaled": qk_dot_scaled,
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "targets_requested": target_list,
        "arms_requested": arm_list,
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 50-B] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    for tid in target_list:
        spec = TARGET_SPECS[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_valid = int(seq_mask.sum().item())

        t_rec: dict = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_valid,
            "bucket": int(seq_mask.shape[0]),
            "arms": {},
            "deltas_vs_control": {},
        }
        payload["targets"][tid] = t_rec

        for aname in arm_list:
            arm = GATE50_ARMS[aname]
            delta_log: list[dict] = []
            diff_stats: dict = {}
            dummy_g45 = Gate45Arm(name=arm.name, kind="control", fmt=None, quant_passes=arm.trunk_mx_passes)
            custom_ops = _build_gate50_trunk_ops(
                base_ops, fast_pol, arm, valid_2d, seq_mask, n_valid, delta_log, qk_dot_scaled=qk_dot_scaled
            )

            with _patch_diffusion_mx(arm.as_diff_arm(), diff_stats):
                rec = _fold_and_score_arm(
                    model=model,
                    base_ops=custom_ops,
                    fast_pol=fast_pol,
                    batch=batch,
                    valid_2d=valid_2d,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=dummy_g45,
                    tid=tid,
                    spec=spec,
                    seed=args.seed,
                    num_recycles=args.num_recycles,
                    num_samples=args.num_samples,
                    num_steps=args.num_steps,
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=args.monlib if args.monlib.is_dir() else None,
                    monlib_sha=args.monlib_sha256,
                )
            rec["contraction_delta_trace"] = delta_log
            rec["diffusion_step_stats"] = diff_stats
            t_rec["arms"][aname] = rec

            if "control_bf16" in t_rec["arms"] and aname != "control_bf16":
                ctrl = t_rec["arms"]["control_bf16"]
                t_rec["deltas_vs_control"][aname] = {
                    "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                    "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                    "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                    "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                    "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
                }

            g_str = ""
            if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
                gm = rec["geometry"]
                g_str = f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
            print(
                f"[Gate 50-B {tid} {aname}] wall={rec['wall_s']}s topTM={rec['top_tm_score']:.4f} "
                f"meanTM={rec['mean_tm_score']:.4f} meanLDDT={rec['mean_lddt']:.4f}{g_str}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del batch, padded_arrays, raw_payload
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\n=== Gate 50-B DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
