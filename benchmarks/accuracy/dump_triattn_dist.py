"""Dump real AF3 4k_10fd TriAttn attention maps & sorted weights for Block 31 (dense) vs Block 45 (sparse)."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as gate60  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate92_nvfp4_compute_and_triattn_probe as gate92  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402


class _DumpComplete(Exception):
    """Raised cleanly right after capturing both target blocks to avoid running the rest of the fold."""


@torch.no_grad()
def _capture_triattn(act: torch.Tensor, pair_mask: torch.Tensor, w, *, transpose: bool, conventions) -> dict[str, np.ndarray]:
    res = gate92._extract_valid_triattn_qkb(
        act, pair_mask, w, transpose=transpose, conventions=conventions, sample_rows=16
    )
    assert res is not None
    q, k, bias, n_valid = res  # q,k: [R, H, N, D]; bias: [H, N, N]
    r_cnt, h_cnt, _, dim = q.shape
    scale = 1.0 / math.sqrt(dim)

    # 1. Exact continuous sorted softmax weights across sampled rows, all heads, 64 evenly spaced queries.
    q_pos = torch.linspace(0, n_valid - 1, 64, device=q.device).long()
    sorted_sum = torch.zeros((n_valid,), device=q.device, dtype=torch.float64)
    n_rows = 0
    for r in range(r_cnt):
        logits = torch.matmul(q[r, :, q_pos, :].float(), k[r].float().transpose(-1, -2)) * scale + bias[:, q_pos, :]
        probs = torch.softmax(logits, dim=-1)  # [H, 64, N]
        p_sorted, _ = torch.sort(probs, dim=-1, descending=True)
        sorted_sum += p_sorted.to(torch.float64).sum(dim=(0, 1))
        n_rows += int(h_cnt * q_pos.numel())
    sorted_mean = (sorted_sum / max(1, n_rows)).cpu().numpy().astype(np.float32)

    # 2. Full 2D attention heatmap (head-averaged, 64x64 block-pooled over all N_valid x N_valid) for middle row r=R//2.
    r_mid = r_cnt // 2
    blk = 64
    nb = n_valid // blk
    n_crop = nb * blk
    hm_full = torch.zeros((nb, nb), device=q.device, dtype=torch.float32)
    for bi in range(nb):
        qs = slice(bi * blk, (bi + 1) * blk)
        logits = torch.matmul(q[r_mid, :, qs, :].float(), k[r_mid, :, :n_crop, :].float().transpose(-1, -2)) * scale
        logits = logits + bias[:, qs, :n_crop]
        probs = torch.softmax(logits, dim=-1).mean(dim=0)  # [blk, n_crop]
        hm_full[bi] = probs.reshape(blk, nb, blk).mean(dim=(0, 2))

    # 3. Token-level 256x256 zoomed heatmap around the middle of the sequence (head 0 & head-mean).
    z0 = max(0, n_valid // 2 - 128)
    z1 = z0 + 256
    logits_z = torch.matmul(q[r_mid, :, z0:z1, :].float(), k[r_mid, :, :n_valid, :].float().transpose(-1, -2)) * scale
    logits_z = logits_z + bias[:, z0:z1, :n_valid]
    probs_z = torch.softmax(logits_z, dim=-1)  # [H, 256, N_valid]
    hm_zoom_h0 = probs_z[0, :, z0:z1].cpu().numpy().astype(np.float32)
    hm_zoom_mean = probs_z.mean(dim=0)[:, z0:z1].cpu().numpy().astype(np.float32)

    return {
        "n_valid": np.array(n_valid, dtype=np.int32),
        "sorted_mean": sorted_mean,
        "hm_block64": hm_full.cpu().numpy().astype(np.float32),
        "hm_zoom_h0": hm_zoom_h0,
        "hm_zoom_mean": hm_zoom_mean,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    ap.add_argument("--case", default="4k_10fd")
    ap.add_argument("--out-npz", required=True)
    args = ap.parse_args()

    device = torch.device("cuda:0")
    ns = argparse.Namespace(model="af3", weights=None, backend="cute", seed=1, band_rows=64, trimul_band=256)
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), [args.case])
    bpath = cases[0].batch_for("af3")
    assert bpath is not None
    wpath = e2e_driver._resolve_weights_path("af3", None)
    assert wpath is not None
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, _, _ = e2e_driver._load_batch_from_path("af3", bpath, device)

    dumped: dict[str, np.ndarray] = {}
    state = {"in_pf": False, "blk": -1}
    orig_pf = trunk_gpu.pairformer_stack
    orig_ta = trunk_gpu.triangle_attention

    def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < gate79.MAIN_TRUNK_MIN_BLOCKS:
            return orig_pf(blocks, pair, single, pair_mask, seq_mask, policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias)
        state["in_pf"] = True
        pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
        for b_idx, blk_w in enumerate(blocks):
            state["blk"] = b_idx
            pair_w, single_w = trunk_gpu._pairformer_iteration(
                blk_w, pair_w, pair_mask, single_w, seq_mask, policy, conventions, extra_logit_bias
            )
        state["in_pf"] = False
        return pair_w, single_w

    def w_ta(w, act, pair_mask, *, transpose: bool, policy, conventions):
        if state["in_pf"]:
            blk = state["blk"]
            if blk == 31 and not transpose and "b31_sorted_mean" not in dumped:
                cap = _capture_triattn(act, pair_mask, w, transpose=False, conventions=conventions)
                for k, v in cap.items():
                    dumped[f"b31_{k}"] = v
                print("[dump] captured Block 31 (start)", flush=True)
            elif blk == 45 and transpose and "b45_sorted_mean" not in dumped:
                cap = _capture_triattn(act, pair_mask, w, transpose=True, conventions=conventions)
                for k, v in cap.items():
                    dumped[f"b45_{k}"] = v
                print("[dump] captured Block 45 (end)", flush=True)
                raise _DumpComplete()
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    try:
        with gate60._patched_attrs([(trunk_gpu, "pairformer_stack", w_pf), (trunk_gpu, "triangle_attention", w_ta)]):
            gate92._run_fold_forward("af3", params, config, batch, ns, recycles=0, steps=1, samples=1, tracker=None)
    except _DumpComplete:
        pass

    out_p = Path(args.out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, **dumped)
    print(f"[dump] saved {out_p} keys={sorted(dumped.keys())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
