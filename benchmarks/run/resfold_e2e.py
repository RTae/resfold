"""Unified end-to-end benchmark & accuracy comparison driver for ResFold across AF3, Boltz-2, and OpenFold3.

Measures ``control_bf16`` (StreamFold BF16 pair offload baseline) alongside ResFold arms combining Layer 1/3
``ResidualPairStream`` trunk compression and native packed low-bit / tiered / 3D-pruned diffusion caches on a shared
input batch and deterministic random draws. Reports synchronized phase latencies, primary allocated/reserved memory
peaks, packed diffusion PCIe & tiering telemetry, and paired coordinate drift against ``control_bf16``.
"""

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse
import json
import math
import pickle
import re
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch

from src.models.af3 import (
    OfficialAF3Config,
)
from src.models.af3 import (
    PrecisionPolicy as AF3PrecisionPolicy,
)
from src.models.af3 import (
    load_official_params as load_af3_params,
)
from src.models.af3 import (
    random_official_params as random_af3_params,
)
from src.models.af3.features import atom_cross_att_gathers, batch_from_arrays, padded_num_atoms
from src.models.af3.model import Model as AF3Model
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES
from src.models.boltz2.weights import (
    _committed_inventory as boltz2_committed_inventory,
)
from src.models.boltz2.weights import (
    load_params as load_boltz2_params,
)
from src.models.boltz2.weights import (
    random_params as random_boltz2_params,
)
from src.models.openfold3 import model as openfold3_model
from src.models.openfold3.config import DEFAULT_RELEASE as OF3_DEFAULT_RELEASE
from src.models.openfold3.config import RELEASES as OF3_RELEASES
from src.models.openfold3.config import OpenFold3Config
from src.models.openfold3.trunk import Draws as OF3Draws
from src.models.openfold3.trunk import unbatch as of3_unbatch
from src.models.openfold3.weights import (
    _committed_inventory as of3_committed_inventory,
)
from src.models.openfold3.weights import (
    load_params as load_of3_params,
)
from src.models.openfold3.weights import (
    random_params as random_of3_params,
)
from src.runtime.allocator import allocator_in_effect
from src.runtime.memory import close_pair, restore_pair
from src.runtime.offload_list import parse as parse_offload
from src.runtime.packed_logits import (
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_RES_KEEP_FRAC,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
)
from src.runtime.policy import FastPolicy

GIB = float(2**30)
MODELS = ("af3", "boltz2", "openfold3")


class ArmSpec(NamedTuple):
    name: str
    residual_pair_format: str | None
    packed_cache: str | None


ARM_SPECS: dict[str, ArmSpec] = {
    "control_bf16": ArmSpec("control_bf16", None, None),
    "resfold_mxfp8_int4": ArmSpec("resfold_mxfp8_int4", "mxfp8_i4lo", "int4"),
    "resfold_mxfp8_u2max3d": ArmSpec("resfold_mxfp8_u2max3d", "mxfp8_i4lo", "u2max-3d"),
    "resfold_mxfp8_res": ArmSpec("resfold_mxfp8_res", "mxfp8_i4lo", "u2max-3d-res"),
    "resfold_mxfp8_tiered": ArmSpec("resfold_mxfp8_tiered", "mxfp8_i4lo", "u2max-3d-tiered"),
    "resfold_int4_tiered": ArmSpec("resfold_int4_tiered", "int4_i8lo", "u2max-3d-tiered"),
}

DEFAULT_ARMS = ("control_bf16", "resfold_mxfp8_res", "resfold_mxfp8_tiered")

_BOLTZ2_READ_KEYS = frozenset({
    "asym_id", "atom_pad_mask", "atom_to_token", "contact_conditioning", "contact_pair_index", "cyclic_period",
    "deletion_mean", "deletion_value", "entity_id", "frames_idx", "has_deletion", "method_feature", "modified",
    "mol_type", "msa", "msa_mask", "msa_paired", "profile", "ref_atom_name_chars", "ref_charge", "ref_element",
    "ref_pos", "ref_space_uid", "res_type", "residue_index", "sym_id", "template_ca", "template_cb", "template_force",
    "template_frame_rot", "template_frame_t", "template_mask", "template_mask_cb", "template_mask_frame",
    "template_restype", "token_bonds", "token_index", "token_pad_mask", "token_to_rep_atom", "type_bonds",
    "visibility_ids",
})


def _git_commit() -> str:
    repo = Path(__file__).resolve().parents[2]
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "describe", "--always", "--dirty", "--abbrev=7"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _reset_peaks(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _peaks_gib(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda":
        return None, None
    torch.cuda.synchronize(device)
    return (
        round(torch.cuda.max_memory_allocated(device) / GIB, 6),
        round(torch.cuda.max_memory_reserved(device) / GIB, 6),
    )


class _PhaseTracker:
    """Record wall seconds and primary/reserved GPU memory peaks for each named phase."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.phases: dict[str, dict[str, float | None]] = {}
        self.t0 = 0.0
        self.run_t0 = 0.0

    def start_run(self) -> None:
        _reset_peaks(self.device)
        now = time.perf_counter()
        self.t0 = now
        self.run_t0 = now

    def mark(self, name: str) -> None:
        _sync_if_cuda(self.device)
        sec = time.perf_counter() - self.t0
        alloc_gib, res_gib = _peaks_gib(self.device)
        self.phases[name] = {
            "seconds": round(sec, 6),
            "peak_allocated_gib": alloc_gib,
            "peak_reserved_gib": res_gib,
        }
        _reset_peaks(self.device)
        self.t0 = time.perf_counter()

    def wall_seconds(self) -> float:
        _sync_if_cuda(self.device)
        return round(time.perf_counter() - self.run_t0, 6)

    def max_peak(self, key: str) -> float | None:
        vals = [row[key] for row in self.phases.values() if row[key] is not None]
        return max(vals) if vals else None


# ------------------------------------------------------------------ Self-Contained Inputs & Weights


def _synthetic_af3_batch(num_tokens: int, *, seed: int = 0) -> dict[str, torch.Tensor]:
    if num_tokens < 4:
        raise ValueError(f"AF3 synthetic batch needs at least 4 tokens, got {num_tokens}")
    rng = np.random.default_rng(seed)
    n_lig = max(2, min(8, num_tokens // 4))
    n_res = num_tokens - n_lig

    chain, res, name = [], [], []
    for r in range(n_res):
        count = min(14, 5 + r % 10)
        chain.append(["A"] * 24)
        res.append([r + 1] * 24)
        name.append([f"X{a}" for a in range(count)] + [""] * (24 - count))
    for a in range(n_lig):
        chain.append(["L"] * 24)
        res.append([a + 1] * 24)
        name.append([f"C{a}"] + [""] * 23)
    chain_arr, res_arr, name_arr = np.array(chain), np.array(res), np.array(name)
    num_atoms = padded_num_atoms(num_tokens)
    gathers = atom_cross_att_gathers(chain_arr, res_arr, name_arr, num_tokens=num_tokens, num_atoms=num_atoms)
    mask = name_arr.astype(bool)

    token_index = np.arange(1, num_tokens + 1, dtype=np.int64)
    residue_index = token_index.copy()
    residue_index[n_res:] = 1
    asym_id = np.ones(num_tokens, dtype=np.int64)
    asym_id[n_res:] = 2

    msa_rows = 6
    msa_mask = np.ones((msa_rows, num_tokens), dtype=bool)
    msa_mask[-1] = False

    template_mask = np.zeros((2, num_tokens, 24), dtype=bool)
    template_mask[0, :n_res, :5] = True

    arrays = {
        "ref_pos": rng.standard_normal((num_tokens, 24, 3)) * 3.0 * mask[..., None],
        "ref_mask": mask,
        "ref_element": rng.integers(1, 20, (num_tokens, 24)) * mask,
        "ref_charge": rng.standard_normal((num_tokens, 24)) * mask,
        "ref_atom_name_chars": rng.integers(0, 64, (num_tokens, 24, 4)) * mask[..., None],
        "ref_space_uid": (res_arr + 100 * (chain_arr == "L")) * mask,
        "pred_dense_atom_mask": mask,
        "aatype": rng.integers(0, 20, num_tokens),
        "profile": rng.random((num_tokens, 31)),
        "deletion_mean": rng.random(num_tokens),
        "token_index": token_index,
        "residue_index": residue_index,
        "asym_id": asym_id,
        "entity_id": asym_id.copy(),
        "sym_id": np.ones(num_tokens, dtype=np.int64),
        "seq_mask": np.ones(num_tokens, dtype=bool),
        "msa": rng.integers(0, 31, (msa_rows, num_tokens), dtype=np.int8) * msa_mask.astype(np.int8),
        "msa_mask": msa_mask,
        "deletion_matrix": rng.integers(0, 3, (msa_rows, num_tokens), dtype=np.int8) * msa_mask.astype(np.int8),
        "template_aatype": rng.integers(0, 20, (2, num_tokens)),
        "template_atom_positions": 5.0 * rng.standard_normal((2, num_tokens, 24, 3)),
        "template_atom_mask": template_mask,
        "token_atoms_to_pseudo_beta:gather_idxs": np.arange(num_tokens, dtype=np.int64) * 24 + np.where(
            np.arange(num_tokens) < n_res, 1, 0
        ),
        "token_atoms_to_pseudo_beta:gather_mask": np.ones(num_tokens, dtype=bool),
        "token_atoms_to_pseudo_beta:input_shape": np.asarray([num_tokens, 24], dtype=np.int64),
        "tokens_to_polymer_ligand_bonds:gather_idxs": np.asarray([[max(0, n_res - 1), n_res]], dtype=np.int64),
        "tokens_to_polymer_ligand_bonds:gather_mask": np.asarray([[True, True]], dtype=bool),
        "tokens_to_ligand_ligand_bonds:gather_idxs": np.asarray([[n_res, min(num_tokens - 1, n_res + 1)]], dtype=np.int64),
        "tokens_to_ligand_ligand_bonds:gather_mask": np.asarray([[True, True]], dtype=bool),
        "seq_length": np.asarray(num_tokens, dtype=np.int64),
        "frames_mask": np.arange(num_tokens) < n_res,
    }
    batch = batch_from_arrays(arrays)
    batch.update(gathers.as_batch())
    return batch


def _synthetic_boltz2_batch(num_tokens: int, *, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    n, atoms_per_token, msa_rows = num_tokens, 5, 5
    real = n * atoms_per_token
    atoms = -(-real // 32) * 32
    token_of_atom = torch.arange(real) // atoms_per_token
    atom_to_token = torch.zeros(1, atoms, n, dtype=torch.long)
    atom_to_token[0, torch.arange(real), token_of_atom] = 1
    atom_mask = torch.zeros(1, atoms)
    atom_mask[0, :real] = 1
    rep = torch.zeros(1, n, atoms, dtype=torch.long)
    rep[0, torch.arange(n), torch.arange(n) * atoms_per_token + 1] = 1
    first = torch.arange(n) * atoms_per_token
    zeros_t = torch.zeros(1, 1, n)
    return {
        "token_index": torch.arange(n)[None],
        "residue_index": torch.arange(n)[None],
        "asym_id": torch.zeros(1, n, dtype=torch.long),
        "entity_id": torch.zeros(1, n, dtype=torch.long),
        "sym_id": torch.zeros(1, n, dtype=torch.long),
        "mol_type": torch.zeros(1, n, dtype=torch.long),
        "res_type": torch.nn.functional.one_hot(torch.randint(2, 22, (1, n), generator=g), 33),
        "token_bonds": torch.zeros(1, n, n, 1),
        "type_bonds": torch.zeros(1, n, n, dtype=torch.long),
        "token_pad_mask": torch.ones(1, n),
        "contact_conditioning": torch.nn.functional.one_hot(torch.zeros(1, n, n, dtype=torch.long), 5),
        "contact_threshold": torch.zeros(1, n, n),
        "contact_pair_index": torch.zeros(1, 2, 0, dtype=torch.long),
        "method_feature": torch.zeros(1, n, dtype=torch.long),
        "modified": torch.zeros(1, n, dtype=torch.long),
        "cyclic_period": torch.zeros(1, n),
        "ref_pos": torch.randn(1, atoms, 3, generator=g) * atom_mask[..., None],
        "ref_charge": torch.zeros(1, atoms),
        "ref_element": torch.nn.functional.one_hot(torch.randint(1, 10, (1, atoms), generator=g), 128)
        * atom_mask[..., None].long(),
        "ref_atom_name_chars": torch.nn.functional.one_hot(torch.randint(0, 64, (1, atoms, 4), generator=g), 64),
        "ref_space_uid": torch.cat([token_of_atom, torch.full((atoms - real,), n)])[None],
        "atom_pad_mask": atom_mask,
        "atom_to_token": atom_to_token,
        "token_to_rep_atom": rep,
        "frames_idx": torch.stack([first, first + 1, first + 2], -1)[None, None],
        "msa": torch.randint(0, 22, (1, msa_rows, n), generator=g),
        "msa_paired": torch.zeros(1, msa_rows, n),
        "deletion_value": torch.zeros(1, msa_rows, n),
        "has_deletion": torch.zeros(1, msa_rows, n, dtype=torch.bool),
        "deletion_mean": torch.zeros(1, n),
        "profile": torch.full((1, n, 33), 1 / 33),
        "msa_mask": torch.ones(1, msa_rows, n, dtype=torch.long),
        "template_restype": torch.zeros(1, 1, n, 33, dtype=torch.long),
        "template_frame_rot": torch.eye(3).expand(1, 1, n, 3, 3).clone(),
        "template_frame_t": torch.zeros(1, 1, n, 3),
        "template_cb": torch.zeros(1, 1, n, 3),
        "template_ca": torch.zeros(1, 1, n, 3),
        "template_mask_cb": zeros_t,
        "template_mask_frame": zeros_t,
        "template_mask": zeros_t,
        "visibility_ids": zeros_t,
    }


def _synthetic_of3_batch(num_tokens: int, *, seed: int = 0) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    atoms_per_tok, n_msa, n_templ = 8, 9, 2
    n_atom = num_tokens * atoms_per_tok
    oh = lambda shape, k: torch.nn.functional.one_hot(torch.randint(0, k, shape, generator=g), k).int()  # noqa: E731
    chain = (torch.arange(num_tokens) >= num_tokens // 2).int()
    return {
        "token_index": torch.arange(num_tokens).int(),
        "restype": torch.nn.functional.one_hot(torch.arange(num_tokens) % 20, 32).int(),
        "is_protein": torch.ones(num_tokens).int(),
        "is_rna": torch.zeros(num_tokens).int(),
        "is_dna": torch.zeros(num_tokens).int(),
        "is_ligand": torch.zeros(num_tokens).int(),
        "is_atomized": torch.zeros(num_tokens).int(),
        "token_mask": torch.ones(num_tokens),
        "num_atoms_per_token": torch.full((num_tokens,), atoms_per_tok).int(),
        "start_atom_index": (torch.arange(num_tokens) * atoms_per_tok).int(),
        "atom_mask": torch.ones(n_atom),
        "residue_index": torch.arange(num_tokens).int() - chain * (num_tokens // 2) + 1,
        "asym_id": chain + 1,
        "entity_id": chain + 1,
        "sym_id": torch.ones(num_tokens).int(),
        "token_bonds": torch.zeros(num_tokens, num_tokens).int(),
        "atom_to_token_index": torch.arange(num_tokens).repeat_interleave(atoms_per_tok).int(),
        "cyclic_mask": torch.zeros(num_tokens, dtype=torch.bool),
        "ref_pos": torch.randn(n_atom, 3, generator=g),
        "ref_mask": torch.ones(n_atom).int(),
        "ref_element": oh((n_atom,), 119),
        "ref_charge": torch.zeros(n_atom),
        "ref_atom_name_chars": oh((n_atom, 4), 64),
        "ref_space_uid": torch.arange(num_tokens).repeat_interleave(atoms_per_tok).int(),
        "msa": oh((n_msa, num_tokens), 32),
        "has_deletion": torch.zeros(n_msa, num_tokens),
        "deletion_value": torch.zeros(n_msa, num_tokens),
        "deletion_mean": torch.zeros(num_tokens),
        "profile": torch.rand(num_tokens, 32, generator=g),
        "num_paired_seqs": torch.tensor(0).int(),
        "msa_mask": torch.ones(n_msa, num_tokens),
        "template_pseudo_beta_mask": torch.zeros(n_templ, num_tokens),
        "template_backbone_frame_mask": torch.zeros(n_templ, num_tokens),
        "template_restype": torch.zeros(n_templ, num_tokens, 32).int(),
        "template_distogram": torch.zeros(n_templ, num_tokens, num_tokens, 39),
        "template_unit_vector": torch.zeros(n_templ, num_tokens, num_tokens, 3),
    }


def _boltz2_reduced_params(seed: int = 0):
    keep = {
        "pairformer_module.layers": 2,
        "msa_module.layers": 1,
        "confidence_module.pairformer_stack.layers": 2,
        "structure_module.score_model.token_transformer.layers": 2,
        "diffusion_conditioning.token_trans_proj_z": 2,
    }

    def kept(key: str) -> bool:
        for prefix, count in keep.items():
            m = re.match(rf"^{re.escape(prefix)}\.(\d+)\.", key)
            if m and int(m[1]) >= count:
                return False
        return True

    inv = {k: v for k, v in boltz2_committed_inventory().items() if kept(k)}
    return random_boltz2_params(seed=seed, expected=inv)


def _of3_reduced_params(release, seed: int = 0, blocks: int = 2):
    def block_idx(key: str) -> int:
        m = re.search(r"\.blocks\.(\d+)\.", key)
        return int(m.group(1)) if m else -1

    inv = {k: v for k, v in of3_committed_inventory(release).items() if block_idx(k) < blocks}
    return random_of3_params(seed=seed, release=release, expected=inv)


def _load_af3_input(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    if path.is_dir():
        path = path / "af3_batch.pkl.zst"
    import zstandard

    with zstandard.open(path, "rb") as handle:
        payload = pickle.load(handle)
    arrays = payload["batch"] if isinstance(payload, dict) and "batch" in payload else payload
    return batch_from_arrays(arrays, device=device)


def _load_boltz2_input(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    if path.is_dir():
        candidates = sorted(path.glob("*.npz"))
        if not candidates:
            raise FileNotFoundError(f"no .npz batch found in {path}")
        path = candidates[0]
    with np.load(path) as data:
        keys = [k for k in data.files if k.startswith("feat/") and k.removeprefix("feat/") in _BOLTZ2_READ_KEYS]
        return {k.removeprefix("feat/"): torch.from_numpy(data[k].copy()).to(device) for k in keys}


def _load_of3_input(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: torch.from_numpy(np.array(data[k])) for k in data.files if k != "meta"}
    return {k: v.to(device) for k, v in of3_unbatch(arrays).items()}


# ------------------------------------------------------------------ Per-Model Arm Execution


def _extract_coords(model_name: str, out: dict[str, Any]) -> torch.Tensor:
    if model_name == "af3":
        return out["diffusion_samples"]["atom_positions"].detach().cpu().float()
    if model_name == "boltz2":
        return out["sample_atom_coords"].detach().cpu().float()
    return out["atom_positions_predicted"].detach().cpu().float()


def _coord_mask(model_name: str, batch: dict[str, torch.Tensor], samples: int) -> torch.Tensor:
    if model_name == "af3":
        return batch["pred_dense_atom_mask"].detach().cpu().bool()[None].expand(samples, -1, -1)
    if model_name == "boltz2":
        return batch["atom_pad_mask"][0].detach().cpu().bool()[None].expand(samples, -1)
    return batch["atom_mask"].detach().cpu().bool()[None].expand(samples, -1)


def _drift_metrics(
    got: torch.Tensor,
    ctrl: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    diff = (got - ctrl)[mask]
    ref = ctrl[mask]
    if diff.numel() == 0:
        return {"max_abs_diff": 0.0, "rmsd": 0.0, "rel_l2": 0.0}
    max_abs = float(diff.abs().max().item())
    rmsd = float(math.sqrt(float(diff.pow(2).sum().item() / max(1, diff.shape[0]))))
    rel_l2 = float(diff.pow(2).sum().sqrt().item() / max(1e-12, float(ref.pow(2).sum().sqrt().item())))
    return {
        "max_abs_diff": round(max_abs, 6),
        "rmsd": round(rmsd, 6),
        "rel_l2": round(rel_l2, 6),
    }


def _run_af3_once(
    params,
    config: OfficialAF3Config,
    batch: dict[str, torch.Tensor],
    arm: ArmSpec,
    *,
    backend: str,
    band_rows: int,
    trimul_band: int,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    packed_r_cut: float,
    packed_sigma_cut: float,
    packed_res_keep_frac: float | None,
    packed_tier_int4_frac: float,
    packed_tier_u2_3d_frac: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
    policy = FastPolicy(
        backend=backend,
        dtype=torch.bfloat16,
        band_rows=band_rows,
        trimul_band_rows=trimul_band,
    )
    model = AF3Model(
        params,
        config,
        AF3PrecisionPolicy("official"),
        fast_policy=policy,
        offload_whole_trunk=True,
        offload_whole_chained=True,
        residual_pair_format=arm.residual_pair_format,
    )
    telemetry: dict[str, Any] = {}
    sampling: dict[str, Any] = {
        "num_steps": steps,
        "num_samples": samples,
        "attention_backend": backend,
        "token_bias_projection": "triton",
        "band_rows": band_rows,
        "offload_whole": True,
    }
    if arm.packed_cache is None:
        sampling["cache_dtype"] = torch.bfloat16
    else:
        sampling.update({
            "packed_cache": arm.packed_cache,
            "packed_r_cut": packed_r_cut,
            "packed_sigma_cut": packed_sigma_cut,
            "packed_res_keep_frac": packed_res_keep_frac,
            "packed_tier_int4_frac": packed_tier_int4_frac,
            "packed_tier_u2_3d_frac": packed_tier_u2_3d_frac,
            "packed_telemetry_out": telemetry,
        })

    tracker = _PhaseTracker(device)
    tracker.start_run()
    gen = torch.Generator(device=device).manual_seed(seed)
    gathers = model.atom_gathers(batch)
    embeddings = model.run_trunk(batch, num_recycles=recycles, generator=gen, gathers=gathers)
    tracker.mark("trunk")
    diff_kw = dict(sampling)
    if gathers is not None:
        diff_kw.setdefault("gathers", gathers)
    diff_kw["generator"] = gen
    try:
        diff_out = model.sample_diffusion(batch, embeddings, **diff_kw)
        tracker.mark("diffusion")
        restore_pair(embeddings, embeddings["single"].device)
        confidence = model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
        distogram = model.distogram_head(batch, embeddings)
        out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
        tracker.mark("heads")
    finally:
        close_pair(embeddings)
    coords = _extract_coords("af3", out)
    del out, embeddings, confidence, distogram, diff_out
    return coords, telemetry, tracker


def _run_boltz2_once(
    params,
    config: Boltz2Config,
    feats: dict[str, torch.Tensor],
    arm: ArmSpec,
    *,
    backend: str,
    band_rows: int,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    packed_r_cut: float,
    packed_sigma_cut: float,
    packed_res_keep_frac: float | None,
    packed_tier_int4_frac: float,
    packed_tier_u2_3d_frac: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
    precision = boltz2_model.Boltz2Precision("native", backend=backend, band_rows=band_rows)
    offload = (
        parse_offload("pair:trunk+diffusion+confidence", BOLTZ2_RULES, mode="store")
        if arm.residual_pair_format is None
        else parse_offload("none", BOLTZ2_RULES, mode="store")
    )
    msa_indices = boltz2_model.msa_indices_for_passes(feats, recycles + 1, torch.Generator().manual_seed(seed))
    draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device=device).manual_seed(seed + 1))
    telemetry: dict[str, Any] = {}
    tracker = _PhaseTracker(device)
    tracker.start_run()
    out = boltz2_model.fold(
        params,
        feats,
        recycling_steps=recycles,
        sampling_steps=steps,
        samples=samples,
        msa_indices=msa_indices,
        draws=draws,
        mode="store",
        precision=precision,
        config=config,
        offload=offload,
        phase_hook=tracker.mark,
        residual_pair_format=arm.residual_pair_format,
        packed_cache=arm.packed_cache,
        packed_r_cut=packed_r_cut,
        packed_sigma_cut=packed_sigma_cut,
        packed_res_keep_frac=packed_res_keep_frac,
        packed_tier_int4_frac=packed_tier_int4_frac,
        packed_tier_u2_3d_frac=packed_tier_u2_3d_frac,
        packed_telemetry_out=telemetry,
    )
    coords = _extract_coords("boltz2", out)
    del out
    return coords, telemetry, tracker


def _run_of3_once(
    params,
    config: OpenFold3Config,
    batch: dict[str, torch.Tensor],
    arm: ArmSpec,
    *,
    backend: str,
    band_rows: int,
    trimul_band: int,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    packed_r_cut: float,
    packed_sigma_cut: float,
    packed_res_keep_frac: float | None,
    packed_tier_int4_frac: float,
    packed_tier_u2_3d_frac: float,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
    policy = FastPolicy(
        backend=backend,
        dtype=torch.bfloat16,
        band_rows=band_rows,
        trimul_band_rows=trimul_band,
    )
    draws = OF3Draws(generator=torch.Generator(device=device).manual_seed(seed + 1))
    telemetry: dict[str, Any] = {}
    tracker = _PhaseTracker(device)
    tracker.start_run()
    out = openfold3_model.fold(
        params,
        batch,
        policy=policy,
        mode="store",
        num_recycles=recycles,
        num_samples=samples,
        steps=steps,
        draws=draws,
        config=config,
        heads=True,
        on_phase=tracker.mark,
        residual_pair_format=arm.residual_pair_format,
        packed_cache=arm.packed_cache,
        packed_r_cut=packed_r_cut,
        packed_sigma_cut=packed_sigma_cut,
        packed_res_keep_frac=packed_res_keep_frac,
        packed_tier_int4_frac=packed_tier_int4_frac,
        packed_tier_u2_3d_frac=packed_tier_u2_3d_frac,
        packed_telemetry_out=telemetry,
    )
    coords = _extract_coords("openfold3", out)
    del out
    return coords, telemetry, tracker


# ------------------------------------------------------------------ CLI & Orchestration


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True, choices=MODELS, help="Model family to evaluate")
    p.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help=f"Comma-separated arms from: {', '.join(ARM_SPECS)}",
    )
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", type=Path, help="Input batch (.pkl.zst for af3, .npz for boltz2/openfold3)")
    src_group.add_argument("--synthetic", action="store_true", help="Generate a deterministic synthetic batch")
    p.add_argument("--tokens", type=int, default=16, help="Synthetic token count (ignored with --input)")
    p.add_argument("--weights", type=Path, default=None, help="Checkpoint file path (defaults to cluster env vars)")
    p.add_argument("--release", default=OF3_DEFAULT_RELEASE.name, choices=sorted(OF3_RELEASES), help="OpenFold3 release")
    p.add_argument("--recycles", type=int, default=0, help="Recycling steps (0 => 1 trunk pass)")
    p.add_argument("--steps", type=int, default=5, help="Diffusion steps")
    p.add_argument("--samples", type=int, default=1, help="Diffusion samples")
    p.add_argument("--band-rows", type=int, default=64, help="Pair-row band size")
    p.add_argument("--trimul-band", type=int, default=256, help="Triangle-multiplication band size (AF3 & OpenFold3)")
    p.add_argument("--seed", type=int, default=42, help="Shared PRNG seed across arms")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Target torch device")
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "triton"), help="Attention & kernel backend")
    p.add_argument("--warmup", type=int, default=0, help="Untimed warmup forwards per arm")
    p.add_argument("--repeats", type=int, default=1, help="Timed repeats per arm")
    p.add_argument("--r-cut", type=float, default=DEFAULT_CONTACT_RADIUS, help="3D contact radius in Angstrom")
    p.add_argument("--sigma-cut", type=float, default=DEFAULT_SIGMA_CUT, help="Noise threshold for sparse residuals")
    p.add_argument(
        "--res-keep-frac",
        type=float,
        default=None,
        help=f"Top residual tile keep fraction (default {DEFAULT_RES_KEEP_FRAC} for u2max-3d-res, 1.0 otherwise)",
    )
    p.add_argument("--tier-int4-frac", type=float, default=DEFAULT_TIER_INT4_FRAC, help="Fraction of heads in INT4")
    p.add_argument("--tier-u2-3d-frac", type=float, default=DEFAULT_TIER_U2_3D_FRAC, help="Fraction of heads in u2+3D")
    p.add_argument("--out", type=Path, required=True, help="JSON output report path")
    return p


def parse_arms(text: str) -> list[ArmSpec]:
    names = [part.strip() for part in text.split(",") if part.strip()]
    if not names:
        raise ValueError("--arms must name at least one arm")
    unknown = [name for name in names if name not in ARM_SPECS]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; valid options: {tuple(ARM_SPECS)}")
    return [ARM_SPECS[name] for name in names]


def _resolve_weights_path(model: str, explicit: Path | None, *, synthetic: bool = False) -> Path | None:
    if explicit is not None:
        return explicit
    env_key = {
        "af3": "STREAMFOLD_AF3_WEIGHTS",
        "boltz2": "STREAMFOLD_BOLTZ2_WEIGHTS",
        "openfold3": "STREAMFOLD_OF3_WEIGHTS",
    }[model]
    env_val = os.environ.get(env_key)
    if not env_val:
        return None
    path = Path(env_val)
    if synthetic and not path.is_file():
        return None
    return path


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        arms = parse_arms(args.arms)
    except ValueError as exc:
        parser.error(str(exc))

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    backend = ("triton" if device.type == "cuda" else "torch") if args.backend == "auto" else args.backend
    if backend == "triton" and device.type != "cuda":
        parser.error("--backend triton requires a CUDA device")
    if args.warmup < 0 or args.repeats < 1:
        parser.error("--warmup must be >= 0 and --repeats >= 1")
    if args.steps < 2:
        parser.error("--steps must be >= 2")

    weights_path = _resolve_weights_path(args.model, args.weights, synthetic=args.synthetic)
    if not args.synthetic and weights_path is None:
        parser.error(f"real --input requires --weights or the {args.model} weights environment variable")

    # Load model weights + shared batch once before running arms.
    if args.model == "af3":
        if weights_path is not None:
            params = load_af3_params(weights_path).to(device=device)
            config = OfficialAF3Config()
        else:
            params = random_af3_params(seed=args.seed).to(device=device)
            config = OfficialAF3Config(num_msa=4)
        batch = (
            _synthetic_af3_batch(args.tokens, seed=args.seed)
            if args.synthetic
            else _load_af3_input(args.input, device)
        )
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        tokens = int(batch["seq_mask"].shape[0])
    elif args.model == "boltz2":
        if weights_path is not None:
            params = load_boltz2_params(weights_path).to(device=device)
            config = Boltz2Config()
        else:
            params = _boltz2_reduced_params(seed=args.seed).to(device=device)
            config = Boltz2Config(pairformer_blocks=2, msa_blocks=1, confidence_pairformer_blocks=2)
        batch = (
            _synthetic_boltz2_batch(args.tokens, seed=args.seed)
            if args.synthetic
            else _load_boltz2_input(args.input, device)
        )
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        tokens = int(batch["token_pad_mask"].shape[1])
    else:
        rel = OF3_RELEASES[args.release]
        if weights_path is not None:
            params = load_of3_params(weights_path, release=rel).to(device=device)
            config = OpenFold3Config(release=rel)
        else:
            params = _of3_reduced_params(rel, seed=args.seed, blocks=2).to(device=device)
            config = OpenFold3Config(release=rel)
        batch = (
            _synthetic_of3_batch(args.tokens, seed=args.seed)
            if args.synthetic
            else _load_of3_input(args.input, device)
        )
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        tokens = int(batch["token_mask"].shape[0])

    def run_arm(arm: ArmSpec) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.model == "af3":
            return _run_af3_once(
                params, config, batch, arm,
                backend=backend, band_rows=args.band_rows, trimul_band=args.trimul_band,
                recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
                packed_r_cut=args.r_cut, packed_sigma_cut=args.sigma_cut,
                packed_res_keep_frac=args.res_keep_frac, packed_tier_int4_frac=args.tier_int4_frac,
                packed_tier_u2_3d_frac=args.tier_u2_3d_frac, device=device,
            )
        if args.model == "boltz2":
            return _run_boltz2_once(
                params, config, batch, arm,
                backend=backend, band_rows=args.band_rows,
                recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
                packed_r_cut=args.r_cut, packed_sigma_cut=args.sigma_cut,
                packed_res_keep_frac=args.res_keep_frac, packed_tier_int4_frac=args.tier_int4_frac,
                packed_tier_u2_3d_frac=args.tier_u2_3d_frac, device=device,
            )
        return _run_of3_once(
            params, config, batch, arm,
            backend=backend, band_rows=args.band_rows, trimul_band=args.trimul_band,
            recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
            packed_r_cut=args.r_cut, packed_sigma_cut=args.sigma_cut,
            packed_res_keep_frac=args.res_keep_frac, packed_tier_int4_frac=args.tier_int4_frac,
            packed_tier_u2_3d_frac=args.tier_u2_3d_frac, device=device,
        )

    mask = _coord_mask(args.model, batch, args.samples)
    ctrl_coords: torch.Tensor | None = None
    arm_results: dict[str, dict[str, Any]] = {}

    for arm in arms:
        for _ in range(args.warmup):
            w_coords, _, _ = run_arm(arm)
            del w_coords
        runs: list[dict[str, Any]] = []
        first_coords: torch.Tensor | None = None
        last_telemetry: dict[str, Any] = {}
        for rep in range(args.repeats):
            coords, telemetry, tracker = run_arm(arm)
            if first_coords is None:
                first_coords = coords
            last_telemetry = telemetry
            runs.append({
                "repeat": rep,
                "wall_s": tracker.wall_seconds(),
                "phases": tracker.phases,
                "peak_allocated_gib": tracker.max_peak("peak_allocated_gib"),
                "peak_reserved_gib": tracker.max_peak("peak_reserved_gib"),
                "coords_finite": bool(coords.isfinite().all().item()),
            })
        assert first_coords is not None
        if arm.name == "control_bf16":
            ctrl_coords = first_coords
        walls = [r["wall_s"] for r in runs]
        allocs = [r["peak_allocated_gib"] for r in runs if r["peak_allocated_gib"] is not None]
        resvs = [r["peak_reserved_gib"] for r in runs if r["peak_reserved_gib"] is not None]
        arm_results[arm.name] = {
            "residual_pair_format": arm.residual_pair_format,
            "packed_cache": arm.packed_cache,
            "wall_s_median": round(statistics.median(walls), 6),
            "wall_s_min": min(walls),
            "wall_s_max": max(walls),
            "phase_seconds": {k: v["seconds"] for k, v in runs[-1]["phases"].items()},
            "peak_allocated_gib": max(allocs) if allocs else None,
            "peak_reserved_gib": max(resvs) if resvs else None,
            "coords_finite": all(r["coords_finite"] for r in runs),
            "diffusion_telemetry": last_telemetry if last_telemetry else None,
            "repeats": runs,
            "_first_coords": first_coords,
        }

    for name, entry in arm_results.items():
        first_coords = entry.pop("_first_coords")
        if ctrl_coords is not None and name != "control_bf16":
            entry["drift_vs_control_bf16"] = _drift_metrics(first_coords, ctrl_coords, mask)
        else:
            entry["drift_vs_control_bf16"] = None

    ctrl_wall = arm_results.get("control_bf16", {}).get("wall_s_median")
    if ctrl_wall and ctrl_wall > 0:
        for entry in arm_results.values():
            w = entry["wall_s_median"]
            entry["speedup_vs_control_bf16"] = round(ctrl_wall / w, 4) if w > 0 else None

    report = {
        "provenance": {
            "program": "resfold_e2e",
            "commit": _git_commit(),
            "model": args.model,
            "release": args.release if args.model == "openfold3" else None,
            "synthetic": bool(args.synthetic),
            "input": None if args.input is None else str(args.input),
            "weights": None if weights_path is None else str(weights_path),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "backend": backend,
            "allocator": allocator_in_effect(),
            "tokens": tokens,
            "recycles": int(args.recycles),
            "steps": int(args.steps),
            "samples": int(args.samples),
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band) if args.model != "boltz2" else boltz2_model.TRUNK_TRIMUL_BAND_ROWS,
            "seed": int(args.seed),
            "warmup": int(args.warmup),
            "repeats": int(args.repeats),
            "r_cut": float(args.r_cut),
            "sigma_cut": float(args.sigma_cut),
            "res_keep_frac": args.res_keep_frac,
            "tier_int4_frac": float(args.tier_int4_frac),
            "tier_u2_3d_frac": float(args.tier_u2_3d_frac),
        },
        "arms": arm_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
