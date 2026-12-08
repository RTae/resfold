"""AF3 official-vs-ResFold exact-RNG parity diagnostic (`extract-rng` and `replay`).

Isolates whether divergence on bimodal ``2k_30gd`` comes from JAX-vs-PyTorch RNG streams or from
numerical differences across ``PrecisionPolicy("fp32")``, ``PrecisionPolicy("official")`` (``control_bf16``),
8-bit (``resfold_mxfp8_int4``), and 4-bit (``resfold_int4_int4``, ``resfold_int4_u2_only``):
  - ``extract-rng``: runs unmodified ``official-af3`` and saves the exact MSA shuffle permutations,
    sampler draws (``initial``, ``rotation_draws``, ``translation``, ``noise``), sampled trunk embeddings,
    and output coordinates into an ``.npz`` bundle (uses official AF3 JAX venv on cluster).
  - ``replay``: replays the exact recorded RNG bundle across requested PyTorch AF3 / ResFold arms and
    computes embedding drift, Kabsch-aligned RMSD, confidence scores, and optional mmCIF / USalign scores.
  - ``replay --dry``: fast CPU synthetic smoke check exercising all arms without weights or GPUs.

Keep ``src/`` untouched. Never commit outputs derived from DeepMind weights or AF3 references.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import re
import socket
import statistics
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

    from src.models.af3 import OfficialAF3Config
    from src.models.af3.diffusion import SamplerDraws

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GIB = float(2**30)
DEFAULT_ARMS = (
    "fp32_fast",
    "control_bf16",
    "resfold_mxfp8_int4",
    "resfold_int4_int4",
    "resfold_int4_u2_only",
)
DRY_ARMS = (
    "fp32_ref",
    "control_bf16",
    "resfold_mxfp8_int4",
    "resfold_int4_int4",
    "resfold_int4_u2_only",
)
SUPPORTED_REPLAY_ARMS = (
    "fp32_ref",
    "fp32_fast",
    "control_bf16",
    "resfold_mxfp8_int4",
    "resfold_int4_int4",
    "resfold_int4_u2_only",
)


# ------------------------------------------------------------------ RNG Bundle I/O & Geometry Metrics


def save_rng_bundle(
    path: Path,
    *,
    shuffle_perm: np.ndarray,
    initial: np.ndarray,
    rotation_draws: np.ndarray,
    translation: np.ndarray,
    noise: np.ndarray,
    **extras: Any,
) -> None:
    """Atomically write official RNG draws and optional reference tensors to ``path`` (``.npz``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "shuffle_perm": np.asarray(shuffle_perm, dtype=np.int64),
        "initial": np.asarray(initial, dtype=np.float32),
        "rotation_draws": np.asarray(rotation_draws, dtype=np.float32),
        "translation": np.asarray(translation, dtype=np.float32),
        "noise": np.asarray(noise, dtype=np.float32),
    }
    for key, val in extras.items():
        if val is not None:
            arrays[key] = np.asarray(val)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **arrays)
    tmp.replace(path)


def load_rng_bundle(
    path: Path,
    device: torch.device,
) -> tuple[list[torch.Tensor], SamplerDraws, dict[str, np.ndarray]]:
    """Load MSA permutations and diffusion ``SamplerDraws`` from an ``extract-rng`` bundle."""
    import torch

    from src.models.af3.diffusion import SamplerDraws

    with np.load(path, allow_pickle=False) as data:
        raw = {k: np.array(data[k]) for k in data.files}
    perm_arr = np.asarray(raw["shuffle_perm"], dtype=np.int64)
    perms = [torch.from_numpy(perm_arr[i].copy()).to(device=device, dtype=torch.int64) for i in range(perm_arr.shape[0])]
    draws = SamplerDraws(
        initial=torch.from_numpy(np.asarray(raw["initial"], dtype=np.float32).copy()).to(device),
        rotation=torch.from_numpy(np.asarray(raw["rotation_draws"], dtype=np.float32).copy()).to(device),
        translation=torch.from_numpy(np.asarray(raw["translation"], dtype=np.float32).copy()).to(device),
        noise=torch.from_numpy(np.asarray(raw["noise"], dtype=np.float32).copy()).to(device),
    )
    return perms, draws, raw


def embedding_drift(got: torch.Tensor, ref: torch.Tensor, valid_mask: torch.Tensor | None = None) -> dict[str, float]:
    """Compare ``got`` vs ``ref`` over valid entries (``rel_rmse``, ``max_abs``, ``cosine_sim``)."""
    import torch

    gf = got.detach().cpu().float()
    rf = ref.detach().cpu().float()
    if valid_mask is not None:
        m = valid_mask.detach().cpu().bool()
        if m.ndim < gf.ndim:
            m = m.reshape(*m.shape, *([1] * (gf.ndim - m.ndim))).expand_as(gf)
        gf = gf[m]
        rf = rf[m]
    else:
        gf = gf.reshape(-1)
        rf = rf.reshape(-1)
    if gf.numel() == 0:
        return {"rel_rmse": 0.0, "max_abs": 0.0, "cosine_sim": 1.0}
    diff = gf - rf
    ref_norm = float(rf.norm().item())
    got_norm = float(gf.norm().item())
    cos = float(torch.dot(gf, rf).item()) / max(ref_norm * got_norm, 1e-12)
    return {
        "rel_rmse": round(float(diff.norm().item()) / max(ref_norm, 1e-12), 6),
        "max_abs": round(float(diff.abs().max().item()), 6),
        "cosine_sim": round(cos, 6),
    }


def _kabsch_rmsd(got_3: torch.Tensor, ref_3: torch.Tensor) -> tuple[float, float]:
    """Return ``(aligned_rmsd, unaligned_rmsd)`` between two ``[K, 3]`` coordinate tensors."""
    import torch

    if got_3.shape[0] < 3:
        diff = float((got_3 - ref_3).pow(2).sum(-1).mean().sqrt().item()) if got_3.numel() else 0.0
        return diff, diff
    g = got_3.double()
    r = ref_3.double()
    unaligned = float((g - r).pow(2).sum(-1).mean().sqrt().item())
    gc_t = g - g.mean(dim=0, keepdim=True)
    rc_t = r - r.mean(dim=0, keepdim=True)
    cov = gc_t.transpose(0, 1) @ rc_t
    u, _, vh = torch.linalg.svd(cov)
    d = 1.0 if float(torch.linalg.det(u @ vh).item()) >= 0.0 else -1.0
    sign_mat = torch.diag(torch.tensor([1.0, 1.0, d], dtype=torch.float64, device=g.device))
    rot = u @ sign_mat @ vh
    aligned_g = gc_t @ rot
    aligned = float((aligned_g - rc_t).pow(2).sum(-1).mean().sqrt().item())
    return aligned, unaligned


def coord_rmsd_per_sample(
    got: torch.Tensor,
    ref: torch.Tensor,
    atom_mask: torch.Tensor,
) -> dict[str, Any]:
    """Compute per-sample Kabsch-aligned and unaligned heavy-atom RMSDs on ``[S, N, 24, 3]``."""
    g_cpu = got.detach().cpu().float()
    r_cpu = ref.detach().cpu().float()
    m_cpu = atom_mask.detach().cpu().bool()
    n_samples = int(g_cpu.shape[0])
    aligned_list: list[float] = []
    unaligned_list: list[float] = []
    for s in range(n_samples):
        ms = m_cpu[s] if m_cpu.ndim == g_cpu.ndim - 1 else m_cpu
        al, un = _kabsch_rmsd(g_cpu[s][ms], r_cpu[s][ms])
        aligned_list.append(round(al, 5))
        unaligned_list.append(round(un, 5))
    return {
        "aligned_per_sample": aligned_list,
        "unaligned_per_sample": unaligned_list,
        "aligned_median": round(float(statistics.median(aligned_list)), 5),
        "aligned_max": round(float(max(aligned_list)), 5),
    }


def _make_synthetic_rng_bundle(
    batch: Mapping[str, torch.Tensor] | dict[str, torch.Tensor],
    *,
    num_recycles: int,
    num_steps: int,
    num_samples: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Create a deterministic synthetic RNG bundle matching AF3's exact draw shapes."""
    import torch

    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    num_msa = int(batch["msa_mask"].shape[0])
    num_passes = int(num_recycles) + 1
    perms = np.stack([torch.randperm(num_msa, generator=gen, dtype=torch.int64).numpy() for _ in range(num_passes)])
    atom_shape = tuple(int(v) for v in batch["pred_dense_atom_mask"].shape)
    return {
        "shuffle_perm": perms,
        "initial": torch.randn((num_samples, *atom_shape, 3), generator=gen, dtype=torch.float32).numpy(),
        "rotation_draws": torch.randn((num_steps, num_samples, 2, 3), generator=gen, dtype=torch.float32).numpy(),
        "translation": torch.randn((num_steps, num_samples, 3), generator=gen, dtype=torch.float32).numpy(),
        "noise": torch.randn((num_steps, num_samples, *atom_shape, 3), generator=gen, dtype=torch.float32).numpy(),
    }


# ------------------------------------------------------------------ Subcommand 1: Official AF3 extract-rng


def _wrap_diffusion_sample(orig_diff_sample, record_key):
    """Wrap ``diffusion_head.sample`` matching its exact ``(denoising_step, batch, key, config)`` kwargs."""

    def _rec_diff_sample(denoising_step, batch, key, config):
        record_key(key)
        return orig_diff_sample(denoising_step=denoising_step, batch=batch, key=key, config=config)

    return _rec_diff_sample


def _validate_recorded_shuffles(
    logits: np.ndarray,
    gumbel: np.ndarray,
    perms: np.ndarray,
    expected_passes: int,
) -> np.ndarray:
    """Validate recorded MSA permutations and record whether host float64 argsort matches."""
    if (
        perms.ndim != 2
        or perms.shape[0] != expected_passes
        or logits.shape != perms.shape
        or gumbel.shape != perms.shape
        or not np.issubdtype(perms.dtype, np.integer)
    ):
        raise RuntimeError(
            f"invalid recorded MSA shuffle shapes/dtype: logits={logits.shape}, "
            f"gumbel={gumbel.shape}, perms={perms.shape} ({perms.dtype}), expected passes={expected_passes}"
        )
    num_msa = perms.shape[1]
    identity = np.arange(num_msa, dtype=np.int64)
    repro_matches = np.empty(expected_passes, dtype=bool)
    for pass_idx in range(expected_passes):
        if not np.array_equal(np.sort(perms[pass_idx].astype(np.int64)), identity):
            raise RuntimeError(f"pass {pass_idx}: recorded MSA shuffle is not a valid permutation")
        num_rows = int((logits[pass_idx] > -1.0).sum())
        repro = np.argsort(-(logits[pass_idx].astype(np.float64) + gumbel[pass_idx].astype(np.float64)), kind="stable")
        repro_matches[pass_idx] = bool(np.array_equal(repro[:num_rows], perms[pass_idx, :num_rows]))
    return repro_matches


def run_extract_rng(args: argparse.Namespace) -> int:
    """Run unmodified official AF3 and save exact MSA permutations + sampler draws to ``--out-npz``."""
    from tools.official_baseline import af3 as official_af3_runner
    from tools.official_baseline._common import (
        OFFICIAL_SOURCES,
        file_sha256,
        resolve_source_dir,
        short_tmp_dir,
    )

    af3_repo, _ = resolve_source_dir(
        args.af3_repo,
        OFFICIAL_SOURCES["af3"]["path"],
        official_af3_runner.DEFAULT_AF3_REPO,
        OFFICIAL_SOURCES["af3"]["commit"],
        allow_unpinned=args.allow_unpinned,
    )

    cache_root = args.out_npz.parent / "cache"
    if args.device == "cpu":
        for k in list(os.environ):
            if k.startswith(("XLA_", "TF_")) or k == "JAX_PLATFORMS":
                os.environ.pop(k, None)
        jax_cache = cache_root / "jax"
        xdg_cache = cache_root / "xdg"
        tmp_dir = short_tmp_dir(cache_root)
        jax_cache.mkdir(parents=True, exist_ok=True)
        xdg_cache.mkdir(parents=True, exist_ok=True)
        os.environ.update({
            "JAX_PLATFORMS": "cpu",
            "JAX_COMPILATION_CACHE_DIR": str(jax_cache),
            "XDG_CACHE_HOME": str(xdg_cache),
            "TMPDIR": str(tmp_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
        })
    else:
        official_af3_runner._configure_xla_env(argparse.Namespace(memory="docker"), cache_root)

    if str(af3_repo) not in sys.path:
        sys.path.insert(0, str(af3_repo))
    af3_spec = importlib.util.find_spec("alphafold3")
    af3_origin = Path(af3_spec.origin).resolve() if af3_spec and af3_spec.origin else None
    if af3_origin is None or not af3_origin.is_relative_to(af3_repo.resolve()):
        sys.path.insert(0, str(af3_repo / "src"))

    prev_argv = sys.argv
    prog_name = prev_argv[0] if prev_argv else "af3_official_rng_parity.py"
    sys.argv = [prog_name]
    try:
        import haiku as hk
        import jax
        import jax.numpy as jnp
        import run_alphafold
        from alphafold3.model import model as af3_model
        from alphafold3.model import model_config
        from alphafold3.model import params as af3_params
        from alphafold3.model.components import utils
        from alphafold3.model.network import diffusion_head, featurization

        official_af3_runner._parse_absl_flags_without_cli_args(prog_name)
        input_sha = file_sha256(args.fold_input)
        fold_input, example, tokens, padded_tokens, _, _ = official_af3_runner._load_or_featurise_example(
            argparse.Namespace(
                fold_input=args.fold_input,
                example_pklzst=args.example_pklzst,
                seed=args.seed,
            ),
            af3_repo,
            input_sha,
        )
        batch = utils.remove_invalidly_typed_feats(example)

        records: dict[str, list[Any]] = {"shuffle": [], "sampler_key": []}
        orig_sample_idx = featurization.gumbel_argsort_sample_idx
        orig_diff_sample = diffusion_head.sample

        def _rec_shuffle(logits, gumbel, perm):
            records["shuffle"].append((np.asarray(logits), np.asarray(gumbel), np.asarray(perm)))

        def _rec_gumbel_argsort(key, logits):
            gumbel = featurization._padding_consistent_rng(jax.random.gumbel)(key, logits.shape)
            perm = orig_sample_idx(key, logits)
            jax.debug.callback(_rec_shuffle, logits, gumbel, perm, ordered=True)
            return perm

        def _key_data(key):
            return jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key

        _rec_diff_sample = _wrap_diffusion_sample(
            orig_diff_sample,
            lambda key: jax.debug.callback(
                lambda k: records["sampler_key"].append(np.asarray(k)), _key_data(key), ordered=True
            ),
        )

        def _derive_sampler_draws(key_arr: np.ndarray, num_steps: int, num_samples: int, mask_shape: tuple[int, ...]):
            key = jnp.asarray(key_arr)
            key, noise_key = jax.random.split(key)
            initial = np.asarray(jax.random.normal(noise_key, (num_samples,) + mask_shape + (3,)), dtype=np.float32)
            rot_arr = np.empty((num_steps, num_samples, 2, 3), dtype=np.float32)
            tr_arr = np.empty((num_steps, num_samples, 3), dtype=np.float32)
            eps_arr = np.empty((num_steps, num_samples, *mask_shape, 3), dtype=np.float32)
            keys = list(jax.random.split(key, num_samples))
            for step_idx in range(num_steps):
                for s in range(num_samples):
                    keys[s], key_noise, key_aug = jax.random.split(keys[s], 3)
                    rot_k, tr_k = jax.random.split(key_aug)
                    rot_arr[step_idx, s] = np.asarray(jax.random.normal(rot_k, shape=(2, 3)), dtype=np.float32)
                    tr_arr[step_idx, s] = np.asarray(jax.random.normal(tr_k, shape=(3,)), dtype=np.float32)
                    eps_arr[step_idx, s] = np.asarray(jax.random.normal(key_noise, mask_shape + (3,)), dtype=np.float32)
            return {
                "initial": initial,
                "rotation_draws": rot_arr,
                "translation": tr_arr,
                "noise": eps_arr,
            }

        featurization.gumbel_argsort_sample_idx = _rec_gumbel_argsort
        diffusion_head.sample = _rec_diff_sample
        try:
            bfloat16_setting = "all" if args.precision == "official" else "none"
            config = af3_model.Model.Config(
                global_config=model_config.GlobalConfig(
                    bfloat16=bfloat16_setting,
                    flash_attention_implementation=args.flash_attention,
                ),
                return_embeddings=True,
            )
            config.num_recycles = int(args.recycles)
            config.heads.diffusion.eval.num_samples = int(args.samples)
            config.heads.diffusion.eval.steps = int(args.steps)

            forward_fn = hk.transform(lambda b: af3_model.Model(config, name="diffuser")(b))
            raw_params = af3_params.get_model_haiku_params(str(args.model_dir))
            identifier_bytes = b""
            if "__meta__" in raw_params and "__identifier__" in raw_params["__meta__"]:
                identifier_bytes = bytes(np.asarray(raw_params["__meta__"]["__identifier__"]).tobytes())
            model_params = {k: v for k, v in raw_params.items() if k != "__meta__"}

            devices = jax.devices("cpu") if args.device == "cpu" else jax.local_devices(backend="gpu")
            dev = devices[0]
            rng_key = jax.random.PRNGKey(int(args.seed))
            compiled = jax.jit(forward_fn.apply, device=dev).lower(model_params, rng_key, batch).compile()
            d_params, d_key, d_batch = jax.device_put((model_params, rng_key, batch), dev)
            t0 = time.perf_counter()
            out_dev = compiled(d_params, d_key, d_batch)
            official_af3_runner._tree_block_until_ready(out_dev)
            elapsed_s = round(time.perf_counter() - t0, 2)
            out_np = jax.tree.map(np.asarray, out_dev)
            jax.effects_barrier()
            del out_dev, d_params, d_key, d_batch
        finally:
            featurization.gumbel_argsort_sample_idx = orig_sample_idx
            diffusion_head.sample = orig_diff_sample

        if len(records["shuffle"]) != args.recycles + 1 or len(records["sampler_key"]) != 1:
            raise RuntimeError(
                f"unexpected RNG callbacks: {len(records['shuffle'])} shuffles, {len(records['sampler_key'])} sampler keys"
            )
        logits, gumbel, perms = (np.stack(x) for x in zip(*records["shuffle"], strict=True))
        repro_matches = _validate_recorded_shuffles(logits, gumbel, perms, args.recycles + 1)

        draws_np = _derive_sampler_draws(
            records["sampler_key"][0],
            args.steps,
            args.samples,
            tuple(np.asarray(example["pred_dense_atom_mask"]).shape),
        )

        pair_emb = np.asarray(out_np["pair_embeddings"], dtype=np.float32)
        valid_idx = np.nonzero(np.asarray(example["seq_mask"]) > 0.5)[0]
        row_sel = valid_idx[np.linspace(0, len(valid_idx) - 1, min(32, len(valid_idx)), dtype=np.int64)]
        pair_rows = pair_emb[row_sel][:, valid_idx]

        if identifier_bytes:
            out_np["__identifier__"] = identifier_bytes
        inf_results = list(
            af3_model.Model.get_inference_result(batch=example, result=out_np, target_name=fold_input.name)
        )
        scores_list = [float(r.metadata.get("ranking_confidence", np.nan)) for r in inf_results]

        if args.structures_dir is not None:
            name = fold_input.sanitised_name()
            sdir = args.structures_dir / "official_af3" / name
            run_alphafold.write_fold_input_json(fold_input, sdir)
            with official_af3_runner._ensure_af3_terms_of_use_path(af3_repo):
                run_alphafold.write_outputs(
                    all_inference_results=[
                        run_alphafold.ResultsForSeed(seed=args.seed, inference_results=inf_results, full_fold_input=fold_input)
                    ],
                    output_dir=sdir,
                    job_name=name,
                    compress_large_output_files=False,
                    save_terms_of_use=False,
                )

        save_rng_bundle(
            args.out_npz,
            shuffle_perm=perms,
            shuffle_logits=logits,
            shuffle_gumbel=gumbel,
            shuffle_repro_exact_match=repro_matches,
            sampler_key=records["sampler_key"][0],
            initial=draws_np["initial"],
            rotation_draws=draws_np["rotation_draws"],
            translation=draws_np["translation"],
            noise=draws_np["noise"],
            official_single=np.asarray(out_np["single_embeddings"], dtype=np.float32),
            official_pair_rows=pair_rows,
            official_pair_row_idx=row_sel.astype(np.int64),
            official_atom_positions=np.asarray(out_np["diffusion_samples"]["atom_positions"], dtype=np.float32),
            official_ranking_confidence=np.asarray(scores_list, dtype=np.float64),
            seed=np.asarray(args.seed, dtype=np.int64),
            tokens=np.asarray(tokens, dtype=np.int64),
            padded_tokens=np.asarray(padded_tokens, dtype=np.int64),
            recycles=np.asarray(args.recycles, dtype=np.int64),
            steps=np.asarray(args.steps, dtype=np.int64),
            samples=np.asarray(args.samples, dtype=np.int64),
            elapsed_s=np.asarray(elapsed_s, dtype=np.float64),
        )
        print(f"wrote RNG bundle {args.out_npz} ({elapsed_s}s, ranking={scores_list})")
        return 0
    finally:
        sys.argv = prev_argv


# ------------------------------------------------------------------ Subcommand 2: ResFold Exact-RNG Replay


def _run_one_arm(
    arm_name: str,
    params,
    config: OfficialAF3Config,
    batch: dict[str, torch.Tensor],
    perms: Sequence[torch.Tensor],
    draws: SamplerDraws,
    *,
    num_recycles: int,
    num_steps: int,
    num_samples: int,
    backend: str,
    band_rows: int,
    trimul_band: int,
    device: torch.device,
) -> dict[str, Any]:
    import torch

    from benchmarks.run import resfold_e2e as e2e_driver
    from src.models.af3 import PrecisionPolicy
    from src.models.af3.model import Model as AF3Model
    from src.runtime.memory import close_pair, restore_pair
    from src.runtime.policy import FastPolicy
    from src.runtime.resfold import ResFoldConfig

    if arm_name not in SUPPORTED_REPLAY_ARMS:
        raise ValueError(f"unsupported arm {arm_name!r}, expected subset of {SUPPORTED_REPLAY_ARMS}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    if arm_name == "fp32_ref":
        model = AF3Model(params, config, PrecisionPolicy("fp32"))
        sampling: dict[str, Any] = {"num_steps": num_steps, "num_samples": num_samples, "draws": draws}
    elif arm_name == "fp32_fast":
        policy = FastPolicy(backend=backend, dtype=torch.float32, band_rows=band_rows, trimul_band_rows=trimul_band)
        model = AF3Model(
            params, config, PrecisionPolicy("fp32"), fast_policy=policy,
            offload_whole_trunk=True, offload_whole_chained=True,
        )
        sampling = {
            "num_steps": num_steps, "num_samples": num_samples, "draws": draws,
            "attention_backend": backend, "token_bias_projection": "triton",
            "band_rows": band_rows, "offload_whole": True, "cache_dtype": torch.float32,
        }
    elif arm_name == "control_bf16":
        policy = FastPolicy(backend=backend, dtype=torch.bfloat16, band_rows=band_rows, trimul_band_rows=trimul_band)
        model = AF3Model(
            params, config, PrecisionPolicy("official"), fast_policy=policy,
            offload_whole_trunk=True, offload_whole_chained=True,
        )
        sampling = {
            "num_steps": num_steps, "num_samples": num_samples, "draws": draws,
            "attention_backend": backend, "token_bias_projection": "triton",
            "band_rows": band_rows, "offload_whole": True, "cache_dtype": torch.bfloat16,
        }
    else:
        spec = e2e_driver.ARM_SPECS[arm_name]
        cfg = ResFoldConfig(
            residual_pair_format=spec.residual_pair_format,
            packed_cache=spec.packed_cache,
            tier_int4_frac=spec.tier_int4_frac if spec.tier_int4_frac is not None else 0.25,
            tier_u2_3d_frac=spec.tier_u2_3d_frac if spec.tier_u2_3d_frac is not None else 0.75,
            band_rows=band_rows,
            trimul_band_rows=trimul_band,
            backend=backend,
        )
        n_tok = int(batch["seq_mask"].shape[0])
        plan = cfg.resolve_plan(n_tok, device, channels=128, diffusion_blocks=24, diffusion_heads=16)
        policy = cfg.fast_policy(dtype=torch.bfloat16, device=device, plan=plan)
        use_trimul_tiles = plan.trimul_tiles and policy.backend in ("triton", "cute")
        msa_placement = "pinned" if use_trimul_tiles and device.type == "cuda" else "device"
        model = AF3Model(
            params, config, PrecisionPolicy("official"), fast_policy=policy,
            offload_whole_trunk=True, offload_whole_template=True, offload_whole_chained=not use_trimul_tiles,
            msa_placement=msa_placement, trimul_tiles=use_trimul_tiles,
            template_trimul_tiles=use_trimul_tiles, template_sum_in_host=use_trimul_tiles,
            residual_pair_format=cfg.residual_pair_format,
            residual_read_only_hi_bypass=cfg.read_only_hi_bypass,
            residual_pair_hi_placement="host" if plan.pair_hi_on_host else "gpu",
            residual_pair_backend=cfg.backend,
        )
        sampling = {
            "num_steps": num_steps, "num_samples": num_samples, "draws": draws,
            "attention_backend": policy.backend, "token_bias_projection": "triton",
            "band_rows": cfg.band_rows, "offload_whole": True, "packed_cache": cfg.packed_cache,
            "packed_r_cut": cfg.r_cut, "packed_sigma_cut": cfg.sigma_cut,
            "packed_res_keep_frac": cfg.res_keep_frac,
            "packed_tier_int4_frac": cfg.tier_int4_frac,
            "packed_tier_u2_3d_frac": cfg.tier_u2_3d_frac,
            "packed_host_bases": plan.packed_bases_on_host,
        }

    # Execute _forward directly so both trunk embeddings and heads reuse exact recorded MSA & sampler draws.
    gathers = model.atom_gathers(batch)
    embeddings = model.run_trunk(batch, num_recycles=num_recycles, msa_permutations=perms, gathers=gathers)
    if gathers is not None:
        sampling.setdefault("gathers", gathers)
    try:
        diff_out = model.sample_diffusion(batch, embeddings, **sampling)
        restore_pair(embeddings, embeddings["single"].device)
        confidence = model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
        distogram = model.distogram_head(batch, embeddings)
        out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
        out.update(model.confidence_scores(batch, confidence))
        pair_obj = embeddings["pair"]
        single_cpu = embeddings["single"].detach().cpu().float()
        if isinstance(pair_obj, torch.Tensor):
            pair_cpu = pair_obj.detach().cpu().float()
        else:
            pair_cpu = pair_obj.to_dense().detach().cpu().float()
    finally:
        close_pair(embeddings)

    elapsed_s = round(time.perf_counter() - t0, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated(device) / GIB, 4) if device.type == "cuda" else 0.0
    peak_resv = round(torch.cuda.max_memory_reserved(device) / GIB, 4) if device.type == "cuda" else 0.0

    coords = out["diffusion_samples"]["atom_positions"].detach().cpu().float()
    out_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in out.items()}
    return {
        "arm": arm_name,
        "elapsed_s": elapsed_s,
        "peak_allocated_gib": peak_alloc,
        "peak_reserved_gib": peak_resv,
        "coords_finite": bool(coords.isfinite().all().item()),
        "ptm": [round(float(x), 5) for x in out_cpu["ptm"].reshape(-1).tolist()],
        "iptm": [round(float(x), 5) for x in out_cpu["iptm"].reshape(-1).tolist()],
        "ranking_confidence": [round(float(x), 5) for x in out_cpu["ranking_confidence"].reshape(-1).tolist()],
        "single": single_cpu,
        "pair": pair_cpu,
        "coords": coords,
        "raw_out": out_cpu,
    }


def _score_structures_with_usalign(
    sample_cifs: Sequence[str],
    ranking_scores: Sequence[float],
    ref_cif: Path,
    usalign_bin: Path,
) -> list[dict[str, Any]]:
    from benchmarks.accuracy import score_structures as scorer

    results: list[dict[str, Any]] = []
    ref_ca = scorer.polymer_ca(ref_cif)
    for idx, cif_str in enumerate(sample_cifs):
        mod_path = Path(cif_str)
        pred_ca = scorer.polymer_ca(mod_path)
        multichain = max(len(pred_ca), len(ref_ca)) > 1
        tm = scorer.usalign(str(usalign_bin), mod_path, ref_cif, multichain)
        if not pred_ca or not ref_ca:
            chain_map: list[Any] = []
        elif multichain:
            chain_map = tm["chain_map"]
        else:
            chain_map = [(next(iter(pred_ca)), next(iter(ref_ca)))]
        lddt_map, _ = scorer.complete_chain_map(pred_ca, ref_ca, chain_map, "align") if multichain else (chain_map, 0)
        ld = scorer.lddt(pred_ca, ref_ca, lddt_map, "align")
        results.append({
            "sample": idx,
            "ranking_score": float(ranking_scores[idx]) if idx < len(ranking_scores) else None,
            "tm_score": round(float(tm["tm_ref"]), 5),
            "rmsd": round(float(tm["rmsd"]), 5),
            "ca_lddt": round(float(ld["lddt"]), 5),
        })
    return results


def _discover_official_sample_cifs(structures_dir: Path, seed: int) -> list[str]:
    root = structures_dir / "official_af3"
    if not root.is_dir():
        return []
    sample_re = re.compile(rf"^seed-{int(seed)}_sample-(\d+)$")
    found: list[tuple[int, str]] = []
    for path in root.glob(f"*/seed-{int(seed)}_sample-*/*_model.cif"):
        m = sample_re.match(path.parent.name)
        if m is not None:
            found.append((int(m.group(1)), str(path)))
    found.sort(key=lambda pair: pair[0])
    return [item[1] for item in found]


def run_replay(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    from benchmarks.kernels.cute_profile_ab import _git_head
    from benchmarks.run import resfold_benchmark as bench_driver
    from benchmarks.run import resfold_e2e as e2e_driver
    from src.models.af3 import OfficialAF3Config
    from src.models.af3.diffusion import SamplerDraws

    dev_str = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(dev_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    bad = [a for a in arms if a not in SUPPORTED_REPLAY_ARMS]
    if not arms or bad:
        raise ValueError(f"unsupported arms {bad}; expected subset of {SUPPORTED_REPLAY_ARMS}")

    if args.dry:
        n_tok, num_recycles, num_steps, num_samples = 16, 0, 2, 2
        backend = "torch"
        band_rows = 16
        trimul_band = 16
        batch = e2e_driver._place_batch("af3", e2e_driver._synthetic_af3_batch(n_tok, seed=args.seed), device)
        params = e2e_driver.random_af3_params(seed=args.seed).to(device=device)
        config = OfficialAF3Config(num_msa=4)
        bundle = _make_synthetic_rng_bundle(
            batch, num_recycles=num_recycles, num_steps=num_steps, num_samples=num_samples, seed=args.seed + 10
        )
        perms = [torch.from_numpy(bundle["shuffle_perm"][i].copy()).to(device=device, dtype=torch.int64)
                 for i in range(bundle["shuffle_perm"].shape[0])]
        draws = SamplerDraws(
            initial=torch.from_numpy(bundle["initial"]).to(device),
            rotation=torch.from_numpy(bundle["rotation_draws"]).to(device),
            translation=torch.from_numpy(bundle["translation"]).to(device),
            noise=torch.from_numpy(bundle["noise"]).to(device),
        )
        bundle_meta: dict[str, Any] = {}
        case_name = "synthetic_dry"
    else:
        if args.rng_npz is None or not args.rng_npz.is_file():
            raise FileNotFoundError(f"--rng-npz is required and must exist in non-dry mode: {args.rng_npz}")
        wpath = args.weights if args.weights is not None else e2e_driver._resolve_weights_path("af3", None)
        if wpath is None:
            raise FileNotFoundError("missing STREAMFOLD_AF3_WEIGHTS or --weights")
        params = e2e_driver.load_af3_params(wpath).to(device=device)
        config = OfficialAF3Config()
        case_spec = bench_driver.discover_cases(prepared_dir=args.case_dir.parent, cases_filter=(args.case_dir.name,))[0]
        bpath = case_spec.batch_for("af3")
        if bpath is None or not bpath.is_file():
            raise FileNotFoundError(f"missing AF3 batch in {args.case_dir}: {bpath}")
        batch, n_tok, _ = e2e_driver._load_batch_from_path("af3", bpath, device)
        perms, draws, bundle_meta = load_rng_bundle(args.rng_npz, device)
        num_recycles = int(args.recycles if args.recycles is not None else max(0, len(perms) - 1))
        num_steps = int(draws.num_steps)
        num_samples = int(draws.num_samples)
        backend = args.backend
        band_rows = args.band_rows
        trimul_band = args.trimul_band
        case_name = case_spec.name

    seq_mask = batch["seq_mask"].detach().cpu().bool()
    atom_mask = batch["pred_dense_atom_mask"].detach().cpu().bool()
    pair_mask = seq_mask[:, None] & seq_mask[None, :]
    valid_idx = torch.nonzero(seq_mask, as_tuple=False).squeeze(-1)

    off_single = torch.from_numpy(bundle_meta["official_single"]) if "official_single" in bundle_meta else None
    off_pair_rows = torch.from_numpy(bundle_meta["official_pair_rows"]) if "official_pair_rows" in bundle_meta else None
    off_pair_idx = torch.from_numpy(bundle_meta["official_pair_row_idx"]).long() if "official_pair_row_idx" in bundle_meta else None
    off_coords = torch.from_numpy(bundle_meta["official_atom_positions"]) if "official_atom_positions" in bundle_meta else None

    ref_arm_res: dict[str, Any] | None = None
    arm_records: dict[str, Any] = {}
    for arm_name in arms:
        run_res = _run_one_arm(
            arm_name, params, config, batch, perms, draws,
            num_recycles=num_recycles, num_steps=num_steps, num_samples=num_samples,
            backend=backend, band_rows=band_rows, trimul_band=trimul_band, device=device,
        )
        if ref_arm_res is None:
            ref_arm_res = run_res

        rec: dict[str, Any] = {
            "arm": arm_name,
            "elapsed_s": run_res["elapsed_s"],
            "peak_allocated_gib": run_res["peak_allocated_gib"],
            "peak_reserved_gib": run_res["peak_reserved_gib"],
            "coords_finite": run_res["coords_finite"],
            "ptm": run_res["ptm"],
            "iptm": run_res["iptm"],
            "ranking_confidence": run_res["ranking_confidence"],
            "single_drift_vs_ref": embedding_drift(run_res["single"], ref_arm_res["single"], seq_mask),
            "pair_drift_vs_ref": embedding_drift(run_res["pair"], ref_arm_res["pair"], pair_mask),
            "coord_rmsd_vs_ref": coord_rmsd_per_sample(run_res["coords"], ref_arm_res["coords"], atom_mask),
        }
        if off_single is not None:
            rec["single_drift_vs_official"] = embedding_drift(run_res["single"], off_single, seq_mask)
        if off_pair_rows is not None and off_pair_idx is not None:
            got_rows = run_res["pair"][off_pair_idx][:, valid_idx]
            rec["pair_drift_vs_official"] = embedding_drift(got_rows, off_pair_rows, None)
        if off_coords is not None:
            rec["coord_rmsd_vs_official"] = coord_rmsd_per_sample(run_res["coords"], off_coords, atom_mask)

        if args.structures_dir is not None:
            struct_dir = args.structures_dir / arm_name
            meta = bench_driver.write_predicted_structures(
                model_name="af3",
                case_name=case_name,
                seed=args.seed,
                batch=batch,
                out=run_res["raw_out"],
                structures_dir=struct_dir,
                fold_input_path=args.fold_input,
            )
            rec["sample_cifs"] = meta["sample_cifs"]
            if args.reference_cif is not None and args.reference_cif.is_file():
                rec["structure_scores"] = _score_structures_with_usalign(
                    meta["sample_cifs"], run_res["ranking_confidence"], args.reference_cif, args.usalign,
                )

        arm_records[arm_name] = rec
        if arm_name != ref_arm_res["arm"]:
            del run_res
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    official_scores: list[dict[str, Any]] | None = None
    if args.structures_dir is not None and args.reference_cif is not None and args.reference_cif.is_file():
        official_cifs = _discover_official_sample_cifs(args.structures_dir, args.seed)
        if official_cifs:
            off_ranks = (
                [float(x) for x in bundle_meta["official_ranking_confidence"].tolist()]
                if "official_ranking_confidence" in bundle_meta
                else []
            )
            official_scores = _score_structures_with_usalign(
                official_cifs, off_ranks, args.reference_cif, args.usalign,
            )

    return {
        "tool": "af3_official_rng_parity",
        "mode": "dry" if args.dry else "real",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(device),
        "case": case_name,
        "tokens": int(n_tok),
        "num_recycles": num_recycles,
        "num_steps": num_steps,
        "num_samples": num_samples,
        "ref_arm": ref_arm_res["arm"] if ref_arm_res else None,
        "official_ranking_confidence": (
            [round(float(x), 5) for x in bundle_meta["official_ranking_confidence"].tolist()]
            if "official_ranking_confidence" in bundle_meta
            else None
        ),
        "official_structure_scores": official_scores,
        "arms": arm_records,
        "passed": all(r["coords_finite"] for r in arm_records.values()),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AF3 official-vs-ResFold exact-RNG parity diagnostic")
    sub = p.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract-rng", help="Run official AF3 and save exact MSA shuffles + sampler draws")
    ex.add_argument("--fold-input", type=Path, required=True)
    ex.add_argument("--example-pklzst", type=Path, default=None)
    ex.add_argument("--model-dir", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights"))
    ex.add_argument("--af3-repo", type=Path, default=None)
    ex.add_argument("--precision", default="official", choices=("official", "fp32"))
    ex.add_argument("--flash-attention", default="triton", choices=("triton", "xla", "cudnn"))
    ex.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    ex.add_argument("--seed", type=int, default=1)
    ex.add_argument("--recycles", type=int, default=10)
    ex.add_argument("--steps", type=int, default=200)
    ex.add_argument("--samples", type=int, default=5)
    ex.add_argument("--allow-unpinned", action="store_true")
    ex.add_argument("--structures-dir", type=Path, default=None)
    ex.add_argument("--out-npz", type=Path, required=True)

    rp = sub.add_parser("replay", help="Replay exact RNG bundle through PyTorch AF3 / ResFold arms")
    rp.add_argument("--dry", action="store_true", help="Fast CPU synthetic replay across all 5 arms")
    rp.add_argument("--rng-npz", type=Path, default=None)
    rp.add_argument("--case-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data/2k_30gd"))
    rp.add_argument("--weights", type=Path, default=None)
    rp.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    rp.add_argument("--backend", default="triton", choices=("torch", "triton", "cute"))
    rp.add_argument("--device", default="auto", help="Target device ('auto', 'cpu', or 'cuda')")
    rp.add_argument("--recycles", type=int, default=None)
    rp.add_argument("--band-rows", type=int, default=64)
    rp.add_argument("--trimul-band", type=int, default=256)
    rp.add_argument("--seed", type=int, default=1)
    rp.add_argument("--structures-dir", type=Path, default=None)
    rp.add_argument("--fold-input", type=Path, default=None)
    rp.add_argument("--reference-cif", type=Path, default=None)
    rp.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    rp.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "extract-rng":
        return run_extract_rng(args)
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ[VARIABLES[0]] = SCRIPT_DEFAULT
    if args.dry and args.arms == ",".join(DEFAULT_ARMS):
        args.arms = ",".join(DRY_ARMS)
    payload = run_replay(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f".{args.out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
