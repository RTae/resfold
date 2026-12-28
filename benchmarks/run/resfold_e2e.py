"""End-to-end verification driver for ResFold across AF3, Boltz-2, and OpenFold3.

Verifies ``control_bf16`` (StreamFold BF16 pair offload baseline) alongside ResFold arms combining Layer 1/3
``ResidualPairStream`` trunk compression and native packed low-bit / tiered / 3D-pruned diffusion caches across
multiple sequence lengths (default ``2048,4096,8192``). Runs one forward pass per arm at each length and verifies
finite coordinates, packed diffusion telemetry parity, and drift relative to ``control_bf16``.
"""

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse
import gc
import json
import math
import pickle
import re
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
    load_official_params as load_af3_params,
)
from src.models.af3 import (
    random_official_params as random_af3_params,
)
from src.models.af3.features import atom_cross_att_gathers, batch_from_arrays, padded_num_atoms
from src.models.af3.model import resfold_fold as af3_resfold_fold
from src.models.af3.virtualfold import virtualfold_fold as af3_virtualfold_fold
from src.models.boltz2 import diffusion as boltz2_dm
from src.models.boltz2 import model as boltz2_model
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.virtualfold import virtualfold_fold as boltz2_virtualfold_fold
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
from src.models.openfold3.offload import PAIR_INPUTS as OF3_PAIR_INPUTS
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
from src.runtime.packed_logits import (
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_RES_KEEP_FRAC,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
)
from src.runtime.policy import FastPolicy
from src.runtime.resfold import ResFoldConfig
from src.runtime.virtualfold import VirtualFoldConfig

GIB = float(2**30)
MODELS = ("af3", "boltz2", "openfold3")
DEFAULT_TOKENS = "2048,4096,8192"


class ArmSpec(NamedTuple):
    name: str
    residual_pair_format: str | None
    packed_cache: str | None
    tier_int4_frac: float | None = None
    tier_u2_3d_frac: float | None = None
    virtualfold: bool = False
    force_ooc: bool = False
    diffusion_allow_tf32: bool | None = None


ARM_SPECS: dict[str, ArmSpec] = {
    "control_bf16": ArmSpec("control_bf16", None, None),
    "resfold_mxfp8_int4": ArmSpec("resfold_mxfp8_int4", "mxfp8_i4lo", "int4"),
    "resfold_mxfp8_u2_3d": ArmSpec("resfold_mxfp8_u2_3d", "mxfp8_i4lo", "u2max-3d"),
    "resfold_mxfp8_u2_pruned": ArmSpec("resfold_mxfp8_u2_pruned", "mxfp8_i4lo", "u2max-3d-res"),
    "resfold_mxfp8_head_mixed": ArmSpec("resfold_mxfp8_head_mixed", "mxfp8_i4lo", "u2max-3d-tiered"),
    "resfold_int4_int4": ArmSpec("resfold_int4_int4", "int4_i8lo", "int4"),
    "resfold_int4_head_mixed": ArmSpec("resfold_int4_head_mixed", "int4_i8lo", "u2max-3d-tiered"),
    "resfold_int4_u2_only": ArmSpec("resfold_int4_u2_only", "int4_i8lo", "u2max-3d-tiered", 0.0, 0.0),
    "virtualfold_bf16": ArmSpec("virtualfold_bf16", None, None, virtualfold=True, force_ooc=False),
    "virtualfold_bf16_force_ooc": ArmSpec("virtualfold_bf16_force_ooc", None, None, virtualfold=True, force_ooc=True),
    "virtualfold_bf16_tf32": ArmSpec(
        "virtualfold_bf16_tf32", None, None, virtualfold=True, force_ooc=False, diffusion_allow_tf32=True
    ),
}

DEFAULT_ARMS = ("control_bf16", "resfold_mxfp8_u2_pruned", "resfold_mxfp8_head_mixed")

_BOLTZ2_READ_KEYS = frozenset({
    "asym_id", "atom_pad_mask", "atom_to_token", "atom_to_token_idx", "contact_conditioning", "contact_pair_index",
    "contact_unspecified", "cyclic_period", "deletion_mean", "deletion_value", "entity_id", "frames_idx",
    "has_deletion", "method_feature", "modified", "mol_type", "msa", "msa_mask", "msa_paired", "profile",
    "ref_atom_name_chars", "ref_charge", "ref_element", "ref_pos", "ref_space_uid", "res_type", "residue_index",
    "sym_id", "template_ca", "template_cb", "template_force", "template_frame_rot", "template_frame_t",
    "template_mask", "template_mask_cb", "template_mask_frame", "template_restype", "token_bond_edges",
    "token_bonds", "token_index", "token_pad_mask", "token_to_rep_atom", "token_to_rep_atom_idx", "type_bonds",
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
    atom_to_token = torch.zeros(1, atoms, n, dtype=torch.uint8)
    atom_to_token[0, torch.arange(real), token_of_atom] = 1
    atom_mask = torch.zeros(1, atoms)
    atom_mask[0, :real] = 1
    rep = torch.zeros(1, n, atoms, dtype=torch.uint8)
    rep[0, torch.arange(n), torch.arange(n) * atoms_per_token + 1] = 1
    first = torch.arange(n) * atoms_per_token
    zeros_t = torch.zeros(1, 1, n)
    contact_conditioning = torch.zeros(1, n, n, 5, dtype=torch.uint8)
    contact_conditioning[..., 0] = 1
    return {
        "token_index": torch.arange(n)[None],
        "residue_index": torch.arange(n)[None],
        "asym_id": torch.zeros(1, n, dtype=torch.long),
        "entity_id": torch.zeros(1, n, dtype=torch.long),
        "sym_id": torch.zeros(1, n, dtype=torch.long),
        "mol_type": torch.zeros(1, n, dtype=torch.long),
        "res_type": torch.nn.functional.one_hot(torch.randint(2, 22, (1, n), generator=g), 33),
        "token_bonds": torch.zeros(1, n, n, 1, dtype=torch.bfloat16),
        "type_bonds": torch.zeros(1, n, n, dtype=torch.uint8),
        "token_pad_mask": torch.ones(1, n),
        "contact_conditioning": contact_conditioning,
        "contact_threshold": torch.zeros(1, n, n, dtype=torch.bfloat16),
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
    atoms_per_tok, n_msa, n_templ = 8, 9, 1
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
        "token_bonds": torch.zeros(num_tokens, num_tokens, dtype=torch.int8),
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
        "template_restype": torch.zeros(n_templ, num_tokens, 32, dtype=torch.int8),
        "template_distogram": torch.zeros(n_templ, num_tokens, num_tokens, 39, dtype=torch.float32),
        "template_unit_vector": torch.zeros(n_templ, num_tokens, num_tokens, 3, dtype=torch.float32),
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
    from src.models.boltz2.compact import compact_boltz2_feats

    if path.is_dir():
        candidates = sorted(path.glob("*.npz"))
        if not candidates:
            raise FileNotFoundError(f"no .npz batch found in {path}")
        path = candidates[0]
    with np.load(path) as data:
        keys = [k for k in data.files if k.startswith("feat/") and k.removeprefix("feat/") in _BOLTZ2_READ_KEYS]
        feats = {k.removeprefix("feat/"): torch.from_numpy(data[k].copy()) for k in keys}
    return {k: v.to(device) for k, v in compact_boltz2_feats(feats).items()}


def _load_of3_input(path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: torch.from_numpy(np.array(data[k])) for k in data.files if k != "meta"}
    return {
        k: (v if (device.type == "cuda" and k in OF3_PAIR_INPUTS) else v.to(device))
        for k, v in of3_unbatch(arrays).items()
    }


def _place_batch(model: str, batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    keep_host = OF3_PAIR_INPUTS if (model == "openfold3" and device.type == "cuda") else ()
    return {
        k: (v if k in keep_host else v.to(device)) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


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


def _cpu_generator(seed: int) -> torch.Generator:
    """Return a CPU-seeded generator so draws match across GPU architectures."""
    return torch.Generator(device="cpu").manual_seed(int(seed))


def _run_af3_legacy_control(
    params,
    config: OfficialAF3Config,
    batch: dict[str, torch.Tensor],
    *,
    backend: str,
    band_rows: int,
    trimul_band: int,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
    from src.models.af3 import PrecisionPolicy as AF3PrecisionPolicy
    from src.models.af3.model import Model as AF3Model
    from src.runtime.memory import close_pair, restore_pair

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
    )
    sampling: dict[str, Any] = {
        "num_steps": steps,
        "num_samples": samples,
        "attention_backend": backend,
        "token_bias_projection": "triton",
        "band_rows": band_rows,
        "offload_whole": True,
        "cache_dtype": torch.bfloat16,
    }
    tracker = _PhaseTracker(device)
    tracker.start_run()
    gen = _cpu_generator(seed)
    gathers = model.atom_gathers(batch)
    embeddings = model.run_trunk(batch, num_recycles=recycles, generator=gen, gathers=gathers)
    tracker.mark("trunk")
    if gathers is not None:
        sampling.setdefault("gathers", gathers)
    sampling["generator"] = gen
    try:
        diff_out = model.sample_diffusion(batch, embeddings, **sampling)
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
    return coords, {}, tracker


def _run_boltz2_legacy_control(
    params,
    config: Boltz2Config,
    feats: dict[str, torch.Tensor],
    *,
    backend: str,
    band_rows: int,
    trimul_band: int,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
    from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES
    from src.runtime.legacy.offload_list import parse as parse_offload

    precision = boltz2_model.Boltz2Precision(
        "native", backend=backend, band_rows=band_rows, trimul_band_rows=trimul_band
    )
    offload = parse_offload("pair:trunk+diffusion+confidence", BOLTZ2_RULES, mode="recompute")
    # Keep all MSA rows (msa_indices=None) to match native boltz predict and bioir-boltz2.
    draws = boltz2_dm.SamplerDraws(generator=_cpu_generator(seed + 1))
    tracker = _PhaseTracker(device)
    tracker.start_run()
    out = boltz2_model.fold(
        params,
        feats,
        recycling_steps=recycles,
        sampling_steps=steps,
        samples=samples,
        msa_indices=None,
        draws=draws,
        mode="recompute",
        precision=precision,
        config=config,
        offload=offload,
        phase_hook=tracker.mark,
    )
    coords = _extract_coords("boltz2", out)
    del out
    return coords, {}, tracker


def _run_of3_legacy_control(
    params,
    config: OpenFold3Config,
    batch: dict[str, torch.Tensor],
    *,
    backend: str,
    band_rows: int,
    trimul_band: int,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
    from src.models.openfold3.offload_rules import RULES as OF3_RULES
    from src.runtime.legacy.offload_list import parse as parse_offload

    policy = FastPolicy(
        backend=backend,
        dtype=torch.bfloat16,
        band_rows=band_rows,
        trimul_band_rows=trimul_band,
    )
    offload = parse_offload("pair:trunk+diffusion+confidence", OF3_RULES, mode="recompute")
    draws = OF3Draws(generator=_cpu_generator(seed + 1))
    tracker = _PhaseTracker(device)
    tracker.start_run()
    out = openfold3_model.fold(
        params,
        batch,
        policy=policy,
        mode="recompute",
        offload=offload,
        num_recycles=recycles,
        num_samples=samples,
        steps=steps,
        draws=draws,
        config=config,
        heads=True,
        on_phase=tracker.mark,
    )
    coords = _extract_coords("openfold3", out)
    del out
    return coords, {}, tracker


def _run_resfold_arm(
    model_name: str,
    params,
    config,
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
    assert arm.residual_pair_format is not None and arm.packed_cache is not None
    cfg = ResFoldConfig(
        residual_pair_format=arm.residual_pair_format,
        packed_cache=arm.packed_cache,
        r_cut=packed_r_cut,
        sigma_cut=packed_sigma_cut,
        res_keep_frac=packed_res_keep_frac,
        tier_int4_frac=packed_tier_int4_frac if arm.tier_int4_frac is None else arm.tier_int4_frac,
        tier_u2_3d_frac=packed_tier_u2_3d_frac if arm.tier_u2_3d_frac is None else arm.tier_u2_3d_frac,
        band_rows=band_rows,
        trimul_band_rows=trimul_band,
        backend=backend,
    )
    telemetry: dict[str, Any] = {}
    tracker = _PhaseTracker(device)
    tracker.start_run()
    if model_name == "af3":
        gen = _cpu_generator(seed)
        out = af3_resfold_fold(
            params,
            batch,
            cfg,
            config=config,
            num_recycles=recycles,
            num_samples=samples,
            steps=steps,
            generator=gen,
            on_phase=tracker.mark,
            packed_telemetry_out=telemetry,
        )
    elif model_name == "boltz2":
        # Keep all MSA rows (msa_indices=None) to match native boltz predict and bioir-boltz2.
        draws = boltz2_dm.SamplerDraws(generator=_cpu_generator(seed + 1))
        out = boltz2_model.resfold_fold(
            params,
            batch,
            cfg,
            config=config,
            recycling_steps=recycles,
            sampling_steps=steps,
            samples=samples,
            msa_indices=None,
            draws=draws,
            phase_hook=tracker.mark,
            packed_telemetry_out=telemetry,
        )
    else:
        draws = OF3Draws(generator=_cpu_generator(seed + 1))
        out = openfold3_model.resfold_fold(
            params,
            batch,
            cfg,
            config=config,
            num_recycles=recycles,
            num_samples=samples,
            steps=steps,
            draws=draws,
            heads=True,
            on_phase=tracker.mark,
            packed_telemetry_out=telemetry,
        )
    coords = _extract_coords(model_name, out)
    del out
    return coords, telemetry, tracker


def _validate_model_arm(model_name: str, arm: ArmSpec) -> None:
    if arm.virtualfold and arm.diffusion_allow_tf32 is True and model_name != "af3":
        raise ValueError(
            f"arm {arm.name!r} (VirtualFold TF32 diffusion) supports model 'af3' only until "
            f"Boltz-2 Step 2 lands; got model={model_name!r} (no silent fallback)"
        )
    if arm.virtualfold and model_name not in ("af3", "boltz2"):
        raise ValueError(
            f"arm {arm.name!r} (VirtualFold) supports models ('af3', 'boltz2') only; "
            f"got model={model_name!r} (no silent fallback)"
        )


def _resolve_arm_backend(requested_backend: str, arm: ArmSpec, device: torch.device) -> str:
    """Resolve ``--backend`` for one arm without silently routing VirtualFold to unfused PyTorch on CUDA."""
    if requested_backend == "auto":
        if device.type != "cuda":
            return "torch"
        return "cute" if arm.virtualfold else "triton"
    if requested_backend == "triton" and arm.virtualfold and device.type == "cuda":
        raise RuntimeError(
            f"arm {arm.name!r} (VirtualFold) on CUDA refuses --backend triton (no silent fallback to unfused "
            "PyTorch offset-bias attention); pass --backend cute or --backend auto"
        )
    return requested_backend


def _run_virtualfold_arm(
    model_name: str,
    params,
    config,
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
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
    _validate_model_arm(model_name, arm)
    cfg = VirtualFoldConfig(
        backend=backend,
        pair_dtype=torch.bfloat16,
        l_orb_dtype=torch.bfloat16,
        band_rows=band_rows,
        trimul_band_rows=trimul_band,
        force_ooc=arm.force_ooc,
        diffusion_allow_tf32=arm.diffusion_allow_tf32,
    )
    tracker = _PhaseTracker(device)
    tracker.start_run()
    if model_name == "af3":
        gen = _cpu_generator(seed)
        out = af3_virtualfold_fold(
            params,
            batch,
            cfg,
            config=config,
            num_recycles=recycles,
            num_samples=samples,
            steps=steps,
            generator=gen,
            on_phase=tracker.mark,
        )
    else:
        draws = boltz2_dm.SamplerDraws(generator=_cpu_generator(seed + 1))
        out = boltz2_virtualfold_fold(
            params,
            batch,
            cfg,
            config=config,
            recycling_steps=recycles,
            sampling_steps=steps,
            samples=samples,
            msa_indices=None,
            draws=draws,
            phase_hook=tracker.mark,
        )
    telemetry = dict(out.get("virtualfold_telemetry") or {})
    coords = _extract_coords(model_name, out)
    del out
    return coords, telemetry, tracker


# ------------------------------------------------------------------ CLI & Orchestration


def parse_tokens(text: str) -> list[int]:
    """Parse a comma-separated list of positive token counts."""
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("--tokens must name at least one positive integer")
    out: list[int] = []
    for part in parts:
        try:
            n = int(part)
        except ValueError as exc:
            raise ValueError(f"invalid token count {part!r}: expected positive integer") from exc
        if n <= 0:
            raise ValueError(f"token count must be positive, got {n}")
        out.append(n)
    return out


def parse_inputs(text: str) -> list[Path]:
    """Parse a comma-separated list of explicit input batch paths."""
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if not parts:
        raise ValueError("--inputs must name at least one path")
    return [Path(part) for part in parts]


def parse_arms(text: str) -> list[ArmSpec]:
    names = [part.strip() for part in text.split(",") if part.strip()]
    if not names:
        raise ValueError("--arms must name at least one arm")
    unknown = [name for name in names if name not in ARM_SPECS]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; valid options: {tuple(ARM_SPECS)}")
    return [ARM_SPECS[name] for name in names]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", required=True, choices=MODELS, help="Model family to verify")
    p.add_argument(
        "--arms",
        default=",".join(DEFAULT_ARMS),
        help=f"Comma-separated arms from: {', '.join(ARM_SPECS)}",
    )
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--input", type=Path, help="Single input batch (.pkl.zst for af3, .npz for boltz2/openfold3)")
    src_group.add_argument("--inputs", type=str, help="Comma-separated list of explicit input batch paths")
    src_group.add_argument(
        "--input-template",
        type=str,
        help="Input batch path template with {tokens} placeholder (formatted for each entry in --tokens)",
    )
    src_group.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic batches for --tokens")
    p.add_argument("--tokens", default=DEFAULT_TOKENS, help="Comma-separated token lengths (ignored with --input)")
    p.add_argument("--weights", type=Path, default=None, help="Checkpoint file path (defaults to cluster env vars)")
    p.add_argument("--release", default=OF3_DEFAULT_RELEASE.name, choices=sorted(OF3_RELEASES), help="OpenFold3 release")
    p.add_argument("--recycles", type=int, default=0, help="Recycling steps (0 => 1 trunk pass)")
    p.add_argument("--steps", type=int, default=3, help="Diffusion steps")
    p.add_argument("--samples", type=int, default=1, help="Diffusion samples")
    p.add_argument("--band-rows", type=int, default=64, help="Pair-row band size")
    p.add_argument("--trimul-band", type=int, default=256, help="Triangle-multiplication band size")
    p.add_argument("--seed", type=int, default=42, help="Shared PRNG seed across arms")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Target torch device")
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "triton", "cute"), help="Attention & kernel backend")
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
    p.add_argument("--out", type=Path, required=True, help="JSON verification report path")
    return p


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


def _load_model_params(args, device: torch.device, weights_path: Path | None):
    if args.model == "af3":
        if weights_path is not None:
            return load_af3_params(weights_path).to(device=device), OfficialAF3Config()
        return random_af3_params(seed=args.seed).to(device=device), OfficialAF3Config(num_msa=4)
    if args.model == "boltz2":
        if weights_path is not None:
            return load_boltz2_params(weights_path).to(device=device), Boltz2Config()
        return (
            _boltz2_reduced_params(seed=args.seed).to(device=device),
            Boltz2Config(pairformer_blocks=2, msa_blocks=1, confidence_pairformer_blocks=2),
        )
    rel = OF3_RELEASES[args.release]
    if weights_path is not None:
        return load_of3_params(weights_path, release=rel).to(device=device), OpenFold3Config(release=rel)
    return _of3_reduced_params(rel, seed=args.seed, blocks=2).to(device=device), OpenFold3Config(release=rel)


def _batch_tokens(model: str, batch: dict[str, torch.Tensor]) -> int:
    if model == "af3":
        return int(batch["seq_mask"].shape[0])
    if model == "boltz2":
        return int(batch["token_pad_mask"].shape[1])
    return int(batch["token_mask"].shape[0])


def _load_batch_from_path(model: str, path: Path, device: torch.device) -> tuple[dict[str, torch.Tensor], int, str]:
    if model == "af3":
        batch = _load_af3_input(path, device)
    elif model == "boltz2":
        batch = _load_boltz2_input(path, device)
    else:
        batch = _load_of3_input(path, device)
    batch = _place_batch(model, batch, device)
    return batch, _batch_tokens(model, batch), str(path)


def _load_batch_for_case(
    args,
    n_tokens: int | None,
    explicit_path: Path | None,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int, str]:
    if explicit_path is not None:
        return _load_batch_from_path(args.model, explicit_path, device)

    assert n_tokens is not None
    if args.input_template is not None:
        return _load_batch_from_path(args.model, Path(args.input_template.format(tokens=n_tokens)), device)

    if args.model == "af3":
        batch = _synthetic_af3_batch(n_tokens, seed=args.seed)
    elif args.model == "boltz2":
        batch = _synthetic_boltz2_batch(n_tokens, seed=args.seed)
    else:
        batch = _synthetic_of3_batch(n_tokens, seed=args.seed)
    batch = _place_batch(args.model, batch, device)
    return batch, n_tokens, f"synthetic_n{n_tokens}"


def _verify_arm(arm: ArmSpec, steps: int, coords: torch.Tensor, telemetry: dict[str, Any]) -> tuple[dict[str, bool], bool]:
    coords_finite = bool(coords.isfinite().all().item())
    if arm.virtualfold:
        bypassed = bool(telemetry.get("bypassed_m1"))
        checks = {
            "coords_finite": coords_finite,
            "telemetry_present": bool(telemetry),
            "pure_cs_ok": telemetry.get("pure_cs") is True,
            "trimul_engine_ok": telemetry.get("trimul_engine") == ("dense_bypass" if bypassed else "ring_window"),
            "msa_engine_ok": telemetry.get("msa_engine") == ("dense_bypass" if bypassed else "spatial"),
            "opm_mode_ok": telemetry.get("opm_mode") == ("dense_bypass" if bypassed else "exact_per_copy"),
            "active_pinned_zero": telemetry.get("active_pinned_bytes_after") == 0,
        }
        return checks, all(checks.values())
    if arm.packed_cache is None:
        checks = {
            "coords_finite": coords_finite,
            "telemetry_present": True,
            "telemetry_fmt_match": True,
            "telemetry_steps_ok": True,
            "telemetry_gpu_base_positive": True,
            "telemetry_tier_counts_ok": True,
        }
    else:
        telemetry_present = bool(telemetry)
        fmt_match = telemetry.get("fmt") == arm.packed_cache
        steps_ok = int(telemetry.get("steps_total", 0)) >= steps
        gpu_base_ok = (int(telemetry.get("gpu_base_nbytes", 0)) + int(telemetry.get("host_base_nbytes", 0))) > 0
        tier_ok = isinstance(telemetry.get("tier_counts"), dict) if arm.packed_cache == "u2max-3d-tiered" else True
        checks = {
            "coords_finite": coords_finite,
            "telemetry_present": telemetry_present,
            "telemetry_fmt_match": fmt_match,
            "telemetry_steps_ok": steps_ok,
            "telemetry_gpu_base_positive": gpu_base_ok,
            "telemetry_tier_counts_ok": tier_ok,
        }
    return checks, all(checks.values())


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        arms = parse_arms(args.arms)
    except ValueError as exc:
        parser.error(str(exc))
    for arm in arms:
        _validate_model_arm(args.model, arm)

    explicit_paths: list[Path] | None = None
    if args.input is not None:
        cases: list[tuple[int | None, Path | None]] = [(None, args.input)]
    elif args.inputs is not None:
        try:
            explicit_paths = parse_inputs(args.inputs)
        except ValueError as exc:
            parser.error(str(exc))
        cases = [(None, p) for p in explicit_paths]
    else:
        try:
            token_list = parse_tokens(args.tokens)
        except ValueError as exc:
            parser.error(str(exc))
        cases = [(n, None) for n in token_list]

    if args.input_template is not None and "{tokens}" not in args.input_template:
        parser.error("--input-template must contain '{tokens}' placeholder")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    arm_backends = {arm.name: _resolve_arm_backend(args.backend, arm, device) for arm in arms}
    for arm_name, arm_backend in arm_backends.items():
        if arm_backend in ("triton", "cute") and device.type != "cuda":
            parser.error(f"--backend {arm_backend} requires a CUDA device (arm {arm_name!r})")
    unique_backends = tuple(dict.fromkeys(arm_backends.values()))
    backend = unique_backends[0] if len(unique_backends) == 1 else "auto"
    if args.recycles < 0 or args.steps < 2 or args.samples < 1:
        parser.error("--recycles must be >= 0, --steps >= 2, and --samples >= 1")

    weights_path = _resolve_weights_path(args.model, args.weights, synthetic=args.synthetic)
    if not args.synthetic and weights_path is None:
        parser.error(f"real input requires --weights or the {args.model} weights environment variable")

    params, config = _load_model_params(args, device, weights_path)

    def run_arm(arm: ArmSpec, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, Any], _PhaseTracker]:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        arm_backend = arm_backends[arm.name]
        if arm.virtualfold:
            return _run_virtualfold_arm(
                args.model, params, config, batch, arm,
                backend=arm_backend, band_rows=args.band_rows, trimul_band=args.trimul_band,
                recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
                device=device,
            )
        if arm.residual_pair_format is None:
            if args.model == "af3":
                return _run_af3_legacy_control(
                    params, config, batch,
                    backend=arm_backend, band_rows=args.band_rows, trimul_band=args.trimul_band,
                    recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
                    device=device,
                )
            if args.model == "boltz2":
                return _run_boltz2_legacy_control(
                    params, config, batch,
                    backend=arm_backend, band_rows=args.band_rows, trimul_band=args.trimul_band,
                    recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
                    device=device,
                )
            return _run_of3_legacy_control(
                params, config, batch,
                backend=arm_backend, band_rows=args.band_rows, trimul_band=args.trimul_band,
                recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
                device=device,
            )
        return _run_resfold_arm(
            args.model, params, config, batch, arm,
            backend=arm_backend, band_rows=args.band_rows, trimul_band=args.trimul_band,
            recycles=args.recycles, steps=args.steps, samples=args.samples, seed=args.seed,
            packed_r_cut=args.r_cut, packed_sigma_cut=args.sigma_cut,
            packed_res_keep_frac=args.res_keep_frac, packed_tier_int4_frac=args.tier_int4_frac,
            packed_tier_u2_3d_frac=args.tier_u2_3d_frac, device=device,
        )

    lengths_report: dict[str, dict[str, Any]] = {}
    actual_tokens: list[int] = []

    for req_tokens, explicit_path in cases:
        batch, tokens, input_desc = _load_batch_for_case(args, req_tokens, explicit_path, device)
        actual_tokens.append(tokens)
        mask = _coord_mask(args.model, batch, args.samples)
        ctrl_coords: torch.Tensor | None = None
        arm_results: dict[str, dict[str, Any]] = {}

        for arm in arms:
            coords, telemetry, tracker = run_arm(arm, batch)
            checks, passed = _verify_arm(arm, args.steps, coords, telemetry)
            if arm.name == "control_bf16":
                ctrl_coords = coords
            arm_results[arm.name] = {
                "backend": arm_backends[arm.name],
                "residual_pair_format": arm.residual_pair_format,
                "packed_cache": arm.packed_cache,
                "wall_s": tracker.wall_seconds(),
                "phase_seconds": {k: v["seconds"] for k, v in tracker.phases.items()},
                "peak_allocated_gib": tracker.max_peak("peak_allocated_gib"),
                "peak_reserved_gib": tracker.max_peak("peak_reserved_gib"),
                "coords_finite": checks["coords_finite"],
                "checks": checks,
                "passed": passed,
                "diffusion_telemetry": None if arm.virtualfold else (telemetry if telemetry else None),
                "virtualfold_telemetry": telemetry if (arm.virtualfold and telemetry) else None,
                "_coords": coords,
            }

        for name, entry in arm_results.items():
            coords = entry.pop("_coords")
            if ctrl_coords is not None and name != "control_bf16":
                entry["drift_vs_control_bf16"] = _drift_metrics(coords, ctrl_coords, mask)
            else:
                entry["drift_vs_control_bf16"] = None

        report_key = str(tokens) if str(tokens) not in lengths_report else f"{tokens}_{len(lengths_report)}"
        lengths_report[report_key] = {
            "tokens": tokens,
            "input": input_desc,
            "all_passed": all(entry["passed"] for entry in arm_results.values()),
            "arms": arm_results,
        }
        del batch, mask, ctrl_coords
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    overall_passed = bool(lengths_report) and all(item["all_passed"] for item in lengths_report.values())
    report = {
        "provenance": {
            "program": "resfold_e2e",
            "mode": "e2e_test",
            "commit": _git_commit(),
            "model": args.model,
            "release": args.release if args.model == "openfold3" else None,
            "synthetic": bool(args.synthetic),
            "input": None if args.input is None else str(args.input),
            "inputs": None if explicit_paths is None else [str(p) for p in explicit_paths],
            "input_template": args.input_template,
            "weights": None if weights_path is None else str(weights_path),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "backend": backend,
            "allocator": allocator_in_effect(),
            "tokens_requested": actual_tokens,
            "recycles": int(args.recycles),
            "steps": int(args.steps),
            "samples": int(args.samples),
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
            "seed": int(args.seed),
            "r_cut": float(args.r_cut),
            "sigma_cut": float(args.sigma_cut),
            "res_keep_frac": args.res_keep_frac,
            "tier_int4_frac": float(args.tier_int4_frac),
            "tier_u2_3d_frac": float(args.tier_u2_3d_frac),
        },
        "all_passed": overall_passed,
        "lengths": lengths_report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
