"""Gate 43 Probe 2: Cross-recycle active-subgraph locality & delta-quantization mixed precision (Hypothesis D).

Traces all 11 trunk passes (num_recycles=10) of StreamFold AF3 (official BF16 policy) on real complexes
without editing src/, measuring per-token relative pair updates ||dZ_i|| / ||Z_i||, pass-to-pass active-set
persistence (Jaccard), implied cubic O(N^3) savings, and full-vs-delta quantization error (BF16, INT8, MXFP8, NVFP4).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.attention_input_error import bf16_ulp  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    _repo_clean_state,
    quant_int8_sym,
    quant_mxfp8,
    quant_nvfp4,
)
from benchmarks.run.triattn_sparsity import load_complex  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402

DELTA_THRESHOLDS = (0.01, 0.02, 0.05, 0.10, 0.15)


@torch.no_grad()
def compute_pair_delta_metrics(
    prev_pair: torch.Tensor,
    curr_pair: torch.Tensor,
    chunk_rows: int = 256,
) -> tuple[dict, torch.Tensor]:
    """Compute global, per-token ``d_i = ||dZ_i|| / ||Z_i||``, cubic work savings, and pair histogram.

    ``prev_pair`` may reside on CPU (to keep GPU memory bounded) while ``curr_pair`` is on GPU/CPU.
    Returns ``(metrics_dict, d_i_cpu)``.
    """
    n_v = int(curr_pair.shape[0])
    device = curr_pair.device
    row_delta_sq = torch.zeros(n_v, dtype=torch.float64, device=device)
    row_curr_sq = torch.zeros(n_v, dtype=torch.float64, device=device)
    col_delta_sq = torch.zeros(n_v, dtype=torch.float64, device=device)
    col_curr_sq = torch.zeros(n_v, dtype=torch.float64, device=device)
    dot_sum = 0.0
    prev_sq_sum = 0.0
    pair_tot = n_v * n_v
    pair_lt = {t: 0 for t in DELTA_THRESHOLDS}

    for r0 in range(0, n_v, chunk_rows):
        r1 = min(n_v, r0 + chunk_rows)
        c_blk = curr_pair[r0:r1].float()
        p_blk = prev_pair[r0:r1].to(device=device, dtype=torch.float32)
        d_blk = c_blk - p_blk

        c_norm2 = c_blk.pow(2).sum(dim=-1)  # [r, n_v]
        d_norm2 = d_blk.pow(2).sum(dim=-1)  # [r, n_v]
        row_curr_sq[r0:r1] = c_norm2.sum(dim=-1).double()
        row_delta_sq[r0:r1] = d_norm2.sum(dim=-1).double()
        col_curr_sq += c_norm2.sum(dim=0).double()
        col_delta_sq += d_norm2.sum(dim=0).double()

        dot_sum += float((c_blk * p_blk).sum(dtype=torch.float64).item())
        prev_sq_sum += float(p_blk.pow(2).sum(dtype=torch.float64).item())

        p_rel = torch.sqrt(d_norm2) / torch.sqrt(c_norm2).clamp_min(1e-8)
        for t in DELTA_THRESHOLDS:
            pair_lt[t] += int((p_rel < t).sum().item())
        del c_blk, p_blk, d_blk, c_norm2, d_norm2, p_rel

    tot_curr_sq = float(row_curr_sq.sum().clamp_min(1e-12).item())
    tot_delta_sq = float(row_delta_sq.sum().item())
    rel_frob = (tot_delta_sq ** 0.5) / (tot_curr_sq ** 0.5)
    cos_global = dot_sum / ((tot_curr_sq ** 0.5) * max(prev_sq_sum ** 0.5, 1e-12))

    # Per-token change combining row + column fiber energy so both starting & ending nodes agree
    tok_d = torch.sqrt((row_delta_sq + col_delta_sq) / (row_curr_sq + col_curr_sq).clamp_min(1e-16)).float().cpu()
    qs = torch.quantile(tok_d, torch.tensor([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]))
    q_dict = {
        k: round(float(v), 5)
        for k, v in zip(("min", "p10", "p25", "p50", "p75", "p90", "p99", "max"), qs.tolist(), strict=True)
    }
    p10 = max(float(qs[1].item()), 1e-8)
    p50 = max(float(qs[3].item()), 1e-8)
    p90 = float(qs[5].item())
    p99 = float(qs[6].item())

    frozen_tok = {}
    cubic_speedup = {}
    for t in DELTA_THRESHOLDS:
        tag = f"lt_{t:g}"
        f = float((tok_d < t).float().mean().item())
        active_frac = max(1.0 - f, 1.0 / max(n_v, 1))
        frozen_tok[tag] = round(f, 4)
        cubic_speedup[tag] = round(1.0 / (active_frac ** 3), 2)

    return {
        "global_pair_rel_delta": round(rel_frob, 5),
        "global_pair_cos": round(cos_global, 6),
        "token_rel_delta": q_dict,
        "token_spread_p90_p10": round(p90 / p10, 2),
        "token_spread_p99_p50": round(p99 / p50, 2),
        "frozen_token_frac": frozen_tok,
        "implied_cubic_speedup": cubic_speedup,
        "frozen_pair_entry_frac": {f"lt_{t:g}": round(pair_lt[t] / max(pair_tot, 1), 4) for t in DELTA_THRESHOLDS},
    }, tok_d


@torch.no_grad()
def evaluate_delta_quantization(prev_rows: torch.Tensor, curr_rows: torch.Tensor) -> dict:
    """Compare full-tensor quantization ``quant(Z)`` vs delta quantization ``prev + quant(Z - prev)``."""
    cf = curr_rows.float()
    pf = prev_rows.float()
    df = cf - pf
    c_norm = float(cf.pow(2).sum().sqrt().clamp_min(1e-12).item())
    d_norm = float(df.pow(2).sum().sqrt().item())

    # BF16 ULP stochastic baseline error on curr_rows
    ulp = bf16_ulp(cf)
    g = torch.Generator(device=cf.device).manual_seed(7)
    noise = (torch.rand(cf.shape, generator=g, device=cf.device) - 0.5) * ulp
    bf16_ulp_rel = float(noise.pow(2).sum().sqrt().item()) / c_norm

    out: dict[str, object] = {
        "sample_rel_delta_frob": round(d_norm / c_norm, 5),
        "bf16_ulp_rel_frob": round(bf16_ulp_rel, 6),
        "formats": {},
    }
    for name, q_fn in (
        ("int8_1x32", lambda x: quant_int8_sym(x, 32)),
        ("mxfp8_1x32", lambda x: quant_mxfp8(x, 32)),
        ("nvfp4_1x16", lambda x: quant_nvfp4(x, 16)),
    ):
        full_err = float((q_fn(cf) - cf).pow(2).sum().sqrt().item()) / c_norm
        delta_err = float((q_fn(df) - df).pow(2).sum().sqrt().item()) / c_norm
        out["formats"][name] = {
            "full_rel_err": round(full_err, 6),
            "delta_rel_err": round(delta_err, 6),
            "err_reduction": round(full_err / max(delta_err, 1e-12), 2),
            "full_vs_bf16_ulp": round(full_err / max(bf16_ulp_rel, 1e-12), 2),
            "delta_vs_bf16_ulp": round(delta_err / max(bf16_ulp_rel, 1e-12), 2),
        }
    return out


def _jaccard_top_frac(a: torch.Tensor, b: torch.Tensor, frac: float) -> float:
    n = int(a.numel())
    k = max(1, min(n, int(round(frac * n))))
    ia = set(torch.topk(a, k=k).indices.tolist())
    ib = set(torch.topk(b, k=k).indices.tolist())
    return round(len(ia & ib) / max(len(ia | ib), 1), 4)


@torch.no_grad()
def trace_target_recycles(
    name: str,
    batch_path: Path,
    params,
    device: torch.device,
    *,
    num_recycles: int = 10,
    seed: int = 1,
    sample_rows: int = 32,
) -> dict:
    """Run all ``num_recycles + 1`` AF3 trunk passes via ``on_pass`` and record delta locality & quant stats."""
    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    precision = torch.get_float32_matmul_precision()
    tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    batch, info = load_complex(batch_path, device)
    n_v = int(info["tokens"])
    step_s = max(1, n_v // sample_rows)
    s_idx = torch.arange(0, n_v, step_s, dtype=torch.long)[:sample_rows]

    state: dict = {"prev_pair_cpu": None, "prev_single_cpu": None, "prev_tok_d": None, "prev_t": None}
    pass_rows: list[dict] = []

    def on_pass(pass_idx: int, embeddings: dict[str, torch.Tensor]) -> None:
        now = time.perf_counter()
        pair = embeddings["pair"][:n_v, :n_v]
        single = embeddings["single"][:n_v]
        if state["prev_pair_cpu"] is None:
            curr_cpu = pair.to(device="cpu", dtype=torch.bfloat16)
            state["prev_pair_cpu"] = curr_cpu
            state["prev_single_cpu"] = single.detach().to(device="cpu", dtype=torch.float32)
            state["prev_t"] = now
            pass_rows.append({"pass": pass_idx, "pass_s": round(now - t0, 2), "note": "initial_pass"})
            return

        dt = now - state["prev_t"]
        state["prev_t"] = now
        metrics, tok_d = compute_pair_delta_metrics(state["prev_pair_cpu"], pair, chunk_rows=256)
        s_prev = state["prev_single_cpu"].to(device=single.device)
        s_curr = single.float()
        single_rel = float((s_curr - s_prev).pow(2).sum().sqrt().item() / s_curr.pow(2).sum().sqrt().clamp_min(1e-12).item())

        prev_rows = state["prev_pair_cpu"][s_idx].to(device=pair.device)
        curr_rows = pair[s_idx.to(device=pair.device)]
        dquant = evaluate_delta_quantization(prev_rows, curr_rows)
        del prev_rows, curr_rows

        j25 = _jaccard_top_frac(state["prev_tok_d"], tok_d, 0.25) if state["prev_tok_d"] is not None else None
        j50 = _jaccard_top_frac(state["prev_tok_d"], tok_d, 0.50) if state["prev_tok_d"] is not None else None
        state["prev_tok_d"] = tok_d
        state["prev_pair_cpu"] = pair.to(device="cpu", dtype=torch.bfloat16)
        state["prev_single_cpu"] = s_curr.detach().to(device="cpu")

        row = {
            "pass": pass_idx,
            "pass_s": round(dt, 2),
            "single_rel_delta": round(single_rel, 5),
            "active_jaccard_top25": j25,
            "active_jaccard_top50": j50,
            **metrics,
            "delta_quant": dquant,
        }
        pass_rows.append(row)
        print(
            f"[{name} pass {pass_idx:2d}/{num_recycles}] {dt:5.1f}s | "
            f"dZ={metrics['global_pair_rel_delta']:.4f} | "
            f"tok(p10/p50/p90)={metrics['token_rel_delta']['p10']:.4f}/{metrics['token_rel_delta']['p50']:.4f}/{metrics['token_rel_delta']['p90']:.4f} "
            f"spread={metrics['token_spread_p90_p10']:.2f}x | "
            f"froz(<.05)={metrics['frozen_token_frac']['lt_0.05']:.2f} (~{metrics['implied_cubic_speedup']['lt_0.05']:.2f}x) | "
            f"j25={j25} | dq_nvfp4_vs_ulp={dquant['formats']['nvfp4_1x16']['delta_vs_bf16_ulp']:.2f}x",
            flush=True,
        )

    try:
        model = Model(params, OfficialAF3Config(), PrecisionPolicy("official"), fast_policy=FastPolicy())
        gen = torch.Generator(device=device).manual_seed(seed)
        model.run_trunk(batch, num_recycles=num_recycles, generator=gen, on_pass=on_pass)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(precision)

    peak_alloc = round(torch.cuda.max_memory_allocated(device) / 2**30, 3) if device.type == "cuda" else None
    peak_res = round(torch.cuda.max_memory_reserved(device) / 2**30, 3) if device.type == "cuda" else None
    return {
        "target": name,
        "batch": str(batch_path),
        "tokens": n_v,
        "run_bucket": info["run_bucket"],
        "seed": seed,
        "num_recycles": num_recycles,
        "total_s": round(time.perf_counter() - t0, 2),
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_res,
        "passes": pass_rows,
    }


def run_dry_probe() -> dict:
    """Synthetic 4-pass spatial-locality + delta-quantization check on CPU (zero weights)."""
    g = torch.Generator().manual_seed(11)
    n_v, c = 64, 32
    z = torch.randn((n_v, n_v, c), generator=g) * 0.8
    rows = []
    # First half of tokens converges fast (scale=0.015), second half stays active (scale=0.25)
    mask_active = torch.ones((n_v, n_v, 1))
    mask_active[:32, :32] = 0.015
    mask_active[32:, 32:] = 0.25
    mask_active[:32, 32:] = 0.08
    mask_active[32:, :32] = 0.08
    prev_tok = None
    for p in range(1, 4):
        dz = torch.randn((n_v, n_v, c), generator=g) * (0.25 / p) * mask_active
        z_next = z + dz
        m, tok_d = compute_pair_delta_metrics(z.bfloat16(), z_next.bfloat16(), chunk_rows=32)
        dq = evaluate_delta_quantization(z[:16], z_next[:16])
        j25 = _jaccard_top_frac(prev_tok, tok_d, 0.25) if prev_tok is not None else None
        prev_tok = tok_d
        z = z_next
        rows.append({"pass": p, "active_jaccard_top25": j25, **m, "delta_quant": dq})
    return {"target": "dry_synthetic_n64", "passes": rows}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--weights", type=Path,
                   default=Path(os.environ.get("STREAMFOLD_AF3_WEIGHTS",
                                               "/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst")))
    p.add_argument("--target", action="append", default=[],
                   help="NAME=PATH to featurized batch .pkl.zst (repeatable)")
    p.add_argument("--recycles", type=int, default=10)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sample-rows", type=int, default=32)
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--unclean", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    sha, dirty = _repo_clean_state()
    if dirty and not args.unclean and not args.dry_run:
        print(f"REFUSED: dirty tracked checkout at {sha}; commit first or pass --unclean", file=sys.stderr)
        return 1
    dev_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device("cpu" if args.dry_run else dev_name)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "gate": "gate43-probe2-recycle-delta",
        "level": "Level-2 discovery (cross-recycle locality x delta precision)",
        "commit": sha,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "targets": [],
    }
    if args.dry_run:
        t0 = time.perf_counter()
        report["dry_target"] = run_dry_probe()
        report["elapsed_s"] = round(time.perf_counter() - t0, 2)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[dry-run OK] elapsed={report['elapsed_s']}s -> {args.out}")
        return 0

    default_targets = [
        "L1=/mnt/fuse4_data/tae/run/accuracy_long_20260924/features/L1/7uxt-assembly1_seed-1_batch.pkl.zst",
        "R1=/mnt/fuse4_data/tae/run/accuracy_20260924/features/R1/7ewl-assembly1_seed-1_batch.pkl.zst",
        "9RVY=/mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/complexes/9rvy/9rvy_seed-1_batch.pkl.zst",
    ]
    specs = args.target or default_targets
    if not args.weights.exists():
        print(f"FAIL: missing AF3 weights at {args.weights}", file=sys.stderr)
        return 2
    t_w = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"loaded official AF3 weights in {time.perf_counter() - t_w:.2f}s", flush=True)

    for spec in specs:
        name, _, p_str = spec.partition("=")
        bpath = Path(p_str)
        if not name or not bpath.is_file():
            raise FileNotFoundError(f"invalid or missing target batch {spec!r}")
        t_res = trace_target_recycles(
            name, bpath, params, device,
            num_recycles=args.recycles, seed=args.seed, sample_rows=args.sample_rows,
        )
        report["targets"].append(t_res)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
