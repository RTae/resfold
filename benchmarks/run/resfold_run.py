#!/usr/bin/env python3
"""Fold an arbitrary protein/complex input with ResFold across AF3, Boltz-2, and OpenFold3.

Accepts a FASTA file, raw ``--sequence`` (``:``-separated multimer chains), AF3 v4 ``fold_input.json``,
RCSB ``--pdb-id``, prepared case directory, pre-featurized batch (``.pkl.zst`` / ``.npz``), or ``--synthetic``
tokens. Writes heavy-atom mmCIF structures (with per-atom pLDDT in B-factors), ``top_model.cif``,
``viz_data.npz``, and ``run_summary.json``, and optionally renders figures and an interactive 3D HTML viewer
with ``--viz``.
"""

from __future__ import annotations

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse
import csv
import gc
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.models.openfold3.config import DEFAULT_RELEASE as OF3_DEFAULT_RELEASE  # noqa: E402
from src.models.openfold3.config import RELEASES as OF3_RELEASES  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.packed_logits import (  # noqa: E402
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
)

SCHEMA_VERSION = 1
GIB = float(2**30)
VALID_AA_CHARS = frozenset("ACDEFGHIKLMNPQRSTVWYUOXBJZ")
VALID_NAME_RE = re.compile(r"[^A-Za-z0-9_.-]+")

DEFAULT_AF3_PY_CANDIDATES = (
    REPO / "benchmarks-models" / "alphafold3" / ".venv" / "bin" / "python",
    Path("/mnt/fuse4_data/tae/venvs/bench_v2/alphafold3/bin/python"),
    Path("/home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python"),
)
DEFAULT_BOLTZ2_PY_CANDIDATES = (
    Path("/mnt/fuse4_data/tae/venvs/bench_v2/boltz2/bin/python"),
    Path("/mnt/fuse4_data/tae/venvs/bench_v2/boltz2-sm120/bin/python"),
)
DEFAULT_OF3_PY_CANDIDATES = (
    Path("/mnt/fuse4_data/tae/venvs/bench_v2/openfold3-p2-0.4.3/bin/python"),
)


def _clean_name(raw: str, default: str = "resfold_target") -> str:
    clean = VALID_NAME_RE.sub("_", raw.strip()).strip("._-")
    return clean or default


def _validate_protein_sequence(seq: str, label: str) -> str:
    compact = re.sub(r"\s+", "", seq).upper()
    if compact.endswith("*"):
        compact = compact[:-1]
    if not compact:
        raise ValueError(f"empty sequence for {label}")
    bad = sorted({ch for ch in compact if ch not in VALID_AA_CHARS})
    if bad:
        raise ValueError(f"invalid amino-acid character(s) in {label}: {''.join(bad)}")
    return compact


def parse_fasta(text: str) -> list[tuple[str, str]]:
    """Parse one or more protein records from FASTA text into ``[(label, sequence), ...]``."""
    entries: list[tuple[str, list[str]]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(">"):
            header = line[1:].strip().split()[0] if line[1:].strip() else f"chain_{len(entries) + 1}"
            entries.append((header, []))
        else:
            if not entries:
                entries.append(("chain_1", []))
            entries[-1][1].append(line)
    if not entries:
        raise ValueError("FASTA input contains no sequences")
    out: list[tuple[str, str]] = []
    for idx, (label, parts) in enumerate(entries, start=1):
        seq = _validate_protein_sequence("".join(parts), f"FASTA record {idx} ({label})")
        out.append((label, seq))
    return out


def parse_sequence_spec(spec: str) -> list[tuple[str, str]]:
    """Parse raw or ``:``-separated multimer protein chains into ``[(label, sequence), ...]``."""
    raw_parts = spec.split(":")
    if not raw_parts or any(not p.strip() for p in raw_parts):
        raise ValueError("--sequence must be a non-empty amino-acid string (or ':'-separated chains)")
    chains: list[tuple[str, str]] = []
    for idx, part in enumerate(raw_parts, start=1):
        cid = bench_driver._chain_label_for_int(idx)
        chains.append((f"chain_{cid}", _validate_protein_sequence(part, f"chain {cid}")))
    return chains


def build_fold_input_from_chains(
    chains: Sequence[tuple[str, str]],
    *,
    name: str,
    seeds: Sequence[int],
    query_only_msa: bool,
) -> dict[str, Any]:
    """Construct an AF3 v4 ``fold_input.json`` dictionary from protein chain tuples."""
    if not chains:
        raise ValueError("cannot build fold_input.json from zero chains")
    grouped: OrderedDict[str, list[str]] = OrderedDict()
    for idx, (_label, seq) in enumerate(chains, start=1):
        cid = bench_driver._chain_label_for_int(idx)
        grouped.setdefault(seq, []).append(cid)

    sequences: list[dict[str, Any]] = []
    for seq, cids in grouped.items():
        prot: dict[str, Any] = {
            "id": cids[0] if len(cids) == 1 else cids,
            "sequence": seq,
        }
        if query_only_msa:
            prot["unpairedMsa"] = f">query\n{seq}\n"
            prot["pairedMsa"] = ""
            prot["templates"] = []
        sequences.append({"protein": prot})

    return {
        "name": _clean_name(name),
        "dialect": "alphafold3",
        "version": 4,
        "modelSeeds": [int(s) for s in seeds],
        "sequences": sequences,
    }


def _parse_seeds(items: Sequence[str]) -> list[int]:
    """Parse non-negative integer seeds from comma- or space-separated CLI values."""
    seeds: list[int] = []
    seen: set[int] = set()
    for raw in items:
        for tok in re.split(r"[\s,]+", raw.strip()):
            if not tok:
                continue
            val = int(tok)
            if val < 0:
                raise ValueError(f"--seeds values must be >= 0, got {val}")
            if val in seen:
                raise ValueError(f"duplicate seed in --seeds: {val}")
            seen.add(val)
            seeds.append(val)
    if not seeds:
        raise ValueError("--seeds must contain at least one integer")
    return seeds


def _resolve_optional_relpath(raw_path: Any, base_dir: Path) -> Any:
    if isinstance(raw_path, str) and raw_path.strip():
        p = Path(raw_path)
        if not p.is_absolute():
            return str((base_dir / p).resolve())
    return raw_path


def normalize_fold_input_json(
    src_json: Path,
    *,
    query_only_msa: bool,
    seeds: Sequence[int],
    name_override: str | None = None,
) -> dict[str, Any]:
    """Validate an AF3 fold-input JSON and populate seeds/default query-only MSAs if requested."""
    doc = json.loads(src_json.read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or not isinstance(doc.get("sequences"), list) or not doc["sequences"]:
        raise ValueError(f"{src_json} must be an AF3 fold_input JSON object with non-empty 'sequences'")
    out = json.loads(json.dumps(doc))
    src_dir = src_json.parent.resolve()
    out.setdefault("dialect", "alphafold3")
    out.setdefault("version", 4)
    out["name"] = _clean_name(name_override or str(out.get("name") or src_json.stem))
    out["modelSeeds"] = [int(s) for s in seeds]
    if "userCCDPath" in out:
        out["userCCDPath"] = _resolve_optional_relpath(out["userCCDPath"], src_dir)

    for entry in out["sequences"]:
        if not isinstance(entry, dict):
            continue
        for kind in ("protein", "rna", "dna", "ligand"):
            obj = entry.get(kind)
            if not isinstance(obj, dict):
                continue
            for pkey in ("unpairedMsaPath", "pairedMsaPath"):
                if pkey in obj:
                    obj[pkey] = _resolve_optional_relpath(obj[pkey], src_dir)
            if isinstance(obj.get("templates"), list):
                for tmpl in obj["templates"]:
                    if isinstance(tmpl, dict) and "mmcifPath" in tmpl:
                        tmpl["mmcifPath"] = _resolve_optional_relpath(tmpl["mmcifPath"], src_dir)
        if query_only_msa:
            if isinstance(entry.get("protein"), dict):
                prot = entry["protein"]
                seq = str(prot.get("sequence") or "")
                if prot.get("unpairedMsa") is None and not prot.get("unpairedMsaPath"):
                    prot["unpairedMsa"] = f">query\n{seq}\n"
                if prot.get("pairedMsa") is None and not prot.get("pairedMsaPath"):
                    prot["pairedMsa"] = ""
                if prot.get("templates") is None:
                    prot["templates"] = []
            if isinstance(entry.get("rna"), dict):
                rna = entry["rna"]
                seq = str(rna.get("sequence") or "")
                if rna.get("unpairedMsa") is None and not rna.get("unpairedMsaPath"):
                    rna["unpairedMsa"] = f">query\n{seq}\n"
    return out


def _detect_input_kind(path: Path, model: str) -> str:
    if path.is_dir():
        return "prepared_dir"
    name_lower = path.name.lower()
    if name_lower.endswith(".pkl.zst"):
        if model != "af3":
            raise ValueError(f".pkl.zst batches are AF3-only; cannot run with --model {model}")
        return "batch_pkl_zst"
    if path.suffix.lower() == ".npz":
        if model not in ("boltz2", "openfold3"):
            raise ValueError(f".npz batches are for boltz2 or openfold3; cannot run with --model {model}")
        return "batch_npz"
    if path.suffix.lower() in (".fasta", ".fa", ".faa"):
        return "fasta"
    if path.suffix.lower() == ".json":
        return "json"
    raise ValueError(
        f"unsupported input path {path} (expected .fasta/.fa/.faa, .json, .pkl.zst, .npz, or prepared directory)"
    )


def _resolve_featurizer_python(model: str, override: Path | None) -> Path:
    if override is not None:
        cand = Path(override)
        if not cand.is_file():
            raise FileNotFoundError(f"--featurizer-python does not exist: {cand}")
        return cand
    env_map = {"af3": "AF3_PY", "boltz2": "B2_PY", "openfold3": "OF3_PY"}
    cand_map = {
        "af3": DEFAULT_AF3_PY_CANDIDATES,
        "boltz2": DEFAULT_BOLTZ2_PY_CANDIDATES,
        "openfold3": DEFAULT_OF3_PY_CANDIDATES,
    }
    env_name = env_map[model]
    if os.environ.get(env_name):
        p = Path(os.environ[env_name])
        if p.is_file():
            return p
    for p in cand_map[model]:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"no {model} featurizer python found; set {env_name} or pass --featurizer-python PATH "
        "(or pass a pre-featurized .pkl.zst / .npz batch or --prep-only on a prepped host)"
    )


def _resolve_pair_weights_dir(model: str) -> Path:
    if model == "boltz2":
        return Path(os.environ.get("B2_WEIGHTS_DIR", "/mnt/fuse4_data/tae/weights/bench_v2/boltz2"))
    if model == "openfold3":
        return Path(os.environ.get("OF3_WEIGHTS_DIR", "/mnt/fuse4_data/tae/weights/bench_v2/openfold3"))
    raise ValueError(f"unexpected pair model {model!r}")


def _run_subprocess(cmd: Sequence[str], *, env: Mapping[str, str] | None = None, step_name: str) -> None:
    proc = subprocess.run(list(cmd), env=dict(env) if env is not None else None, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"{step_name} failed with exit code {proc.returncode}: {' '.join(cmd)}")


def _prepare_real_batches(
    *,
    args,
    raw_fold_json: Path,
    prep_dir: Path,
    target_name: str,
    seeds: Sequence[int],
) -> tuple[dict[int, Path], Path]:
    """Run optional ColabFold MSA + model-specific CPU featurization for raw inputs."""
    prep_dir.mkdir(parents=True, exist_ok=True)
    fold_json = prep_dir / f"{_clean_name(target_name)}.json"
    if args.msa_mode == "colabfold":
        cmd = [
            sys.executable,
            str(REPO / "benchmarks" / "inputs" / "colabfold_msa.py"),
            "--out-dir", str(prep_dir),
        ]
        if args.colabfold_cache is not None:
            cmd.extend(["--cache-dir", str(args.colabfold_cache)])
        cmd.append(str(raw_fold_json))
        _run_subprocess(cmd, step_name="colabfold_msa")
        if not fold_json.is_file():
            candidates = sorted(p for p in prep_dir.glob("*.json") if not p.name.endswith(".msa.json"))
            if not candidates:
                raise FileNotFoundError(f"colabfold_msa wrote no fold input JSON in {prep_dir}")
            fold_json = candidates[0]
    else:
        shutil.copy2(raw_fold_json, fold_json)

    if args.model == "af3":
        af3_py = _resolve_featurizer_python("af3", args.featurizer_python)
        prep_target = REPO / "benchmarks" / "inputs" / "prep_target.py"
        local_af3_repo = REPO / "benchmarks-models" / "alphafold3"
        repo_flag = ["--af3-repo", str(local_af3_repo)] if (local_af3_repo / "run_alphafold.py").is_file() else []
        env = {**os.environ, "JAX_PLATFORMS": "cpu"}
        af3_in = prep_dir / "af3_input.json"
        af3_feat = prep_dir / "af3_features"
        seed_strs = [str(s) for s in seeds]
        _run_subprocess(
            [str(af3_py), str(prep_target), *repo_flag, "stage", "--fold-input", str(fold_json),
             "--seeds", *seed_strs, "--out", str(af3_in)],
            env=env,
            step_name="prep_target stage",
        )
        _run_subprocess(
            [str(af3_py), str(prep_target), *repo_flag, "featurise", "--fold-input", str(af3_in),
             "--seeds", *seed_strs, "--out-dir", str(af3_feat)],
            env=env,
            step_name="prep_target featurise",
        )
        batches: dict[int, Path] = {}
        for s in seeds:
            matches = sorted(af3_feat.glob(f"*_seed-{s}_batch.pkl.zst"))
            if len(matches) != 1:
                raise FileNotFoundError(f"expected 1 seed-{s} AF3 batch under {af3_feat}, found {matches}")
            batches[int(s)] = matches[0]
        return batches, fold_json

    pair_py = _resolve_featurizer_python(args.model, args.featurizer_python)
    weights_dir = _resolve_pair_weights_dir(args.model)
    pair_dir = prep_dir / args.model
    convert_script = REPO / "tools" / "port_accuracy" / "convert.py"
    batch_script = REPO / "tools" / "port_accuracy" / "batch.py"
    _run_subprocess(
        [sys.executable, str(convert_script), "--pair", args.model, "--fold-input", str(fold_json),
         "--out-dir", str(pair_dir)],
        step_name=f"convert {args.model}",
    )
    out_npz = pair_dir / "batch.npz"
    env = dict(os.environ)
    if args.model == "openfold3":
        env["OF3_PARITY_ENV"] = str(pair_py.resolve().parent.parent)
        sf_data_env = env.get("SF_DATA", "")
        sf_data_root = Path(sf_data_env) if sf_data_env else None
        if sf_data_root is not None and sf_data_root.is_absolute() and sf_data_root != Path("/home"):
            work_root = sf_data_root / "tmp"
        else:
            work_root = Path(tempfile.gettempdir())
        work_root.mkdir(parents=True, exist_ok=True)
        work_dir = Path(tempfile.mkdtemp(prefix="resfold_of3_work_", dir=str(work_root)))
        try:
            _run_subprocess(
                [str(pair_py), str(batch_script), "--pair", args.model, "--inputs", str(pair_dir),
                 "--weights-dir", str(weights_dir), "--work-dir", str(work_dir), "--allow-dirty",
                 "--out", str(out_npz)],
                env=env,
                step_name=f"batch {args.model}",
            )
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
    else:
        _run_subprocess(
            [str(pair_py), str(batch_script), "--pair", args.model, "--inputs", str(pair_dir),
             "--weights-dir", str(weights_dir), "--out", str(out_npz)],
            env=env,
            step_name=f"batch {args.model}",
        )
    return {int(s): out_npz for s in seeds}, fold_json


# ------------------------------------------------------------------ Confidence & Viz Bundle Extraction


def _downsample_2d(mat: np.ndarray, max_dim: int = 512) -> tuple[np.ndarray, int]:
    """Block-average a square 2D array to at most ``max_dim x max_dim`` for compact plots/JSON."""
    n = int(mat.shape[0])
    if n <= max_dim or n == 0:
        return mat.astype(np.float32, copy=False), 1
    stride = int(math.ceil(n / float(max_dim)))
    m = n // stride
    if m == 0:
        return mat[:1, :1].astype(np.float32), n
    trimmed = mat[: m * stride, : m * stride].astype(np.float32, copy=False)
    pooled = trimmed.reshape(m, stride, m, stride).mean(axis=(1, 3))
    return pooled.astype(np.float32), stride


def _valid_token_mask(model_name: str, batch: Mapping[str, torch.Tensor]) -> np.ndarray:
    if model_name == "af3":
        return batch["seq_mask"].detach().cpu().numpy().astype(bool).reshape(-1)
    if model_name == "boltz2":
        return batch["token_pad_mask"][0].detach().cpu().numpy().astype(bool).reshape(-1)
    return batch["token_mask"].detach().cpu().numpy().astype(bool).reshape(-1)


def _extract_pae_map(
    model_name: str,
    batch: Mapping[str, torch.Tensor],
    out: Mapping[str, Any],
    top_sample: int,
) -> np.ndarray | None:
    tok_mask = _valid_token_mask(model_name, batch)
    if model_name == "openfold3" and out.get("pae_logits") is not None:
        logits_t = out["pae_logits"]
        if logits_t.ndim == 4:
            logits_t = logits_t[min(top_sample, logits_t.shape[0] - 1)]
        logits_t = logits_t.detach().cpu()
        if logits_t.shape[0] == tok_mask.shape[0] and logits_t.shape[1] == tok_mask.shape[0] and not bool(tok_mask.all()):
            idx_t = torch.as_tensor(np.flatnonzero(tok_mask), dtype=torch.long)
            logits_t = logits_t.index_select(0, idx_t).index_select(1, idx_t)
        n_row = int(logits_t.shape[0])
        n_col = int(logits_t.shape[1])
        nbins = int(logits_t.shape[-1])
        centers = (torch.arange(nbins, dtype=torch.float32) + 0.5) / float(nbins) * 32.0
        pae_out = np.empty((n_row, n_col), dtype=np.float32)
        chunk_rows = 256
        for r0 in range(0, n_row, chunk_rows):
            r1 = min(n_row, r0 + chunk_rows)
            sub_f = logits_t[r0:r1].float()
            pae_out[r0:r1] = (torch.softmax(sub_f, dim=-1) * centers).sum(-1).numpy()
        return pae_out

    pae_t = out.get("full_pae") if model_name == "af3" else (out.get("pae") if model_name == "boltz2" else None)
    if pae_t is None:
        return None
    if pae_t.ndim == 3:
        pae_t = pae_t[min(top_sample, pae_t.shape[0] - 1)]
    elif pae_t.ndim != 2:
        return None
    pae_full = pae_t.detach().cpu().float().numpy()
    if pae_full.shape[0] == tok_mask.shape[0] and pae_full.shape[1] == tok_mask.shape[0] and not bool(tok_mask.all()):
        pae_full = pae_full[np.ix_(tok_mask, tok_mask)]
    return pae_full.astype(np.float32, copy=False)


def _scalar_confidence(
    model_name: str,
    out: Mapping[str, Any],
    top_sample: int,
    *,
    n_chains: int,
) -> dict[str, float | None]:
    def _at(key: str) -> float | None:
        t = out.get(key)
        if t is None:
            return None
        flat = t.detach().cpu().float().reshape(-1)
        if flat.numel() == 0:
            return None
        val = float(flat[min(top_sample, flat.numel() - 1)].item())
        return round(val, 5) if math.isfinite(val) else None

    return {
        "ptm": _at("ptm"),
        "iptm": None if n_chains <= 1 else _at("iptm"),
        "ranking_confidence": _at("ranking_confidence" if model_name == "af3" else "confidence_score"),
    }


def extract_viz_bundle(
    *,
    model_name: str,
    batch: Mapping[str, torch.Tensor],
    out: Mapping[str, Any],
    top_sample: int,
    fold_input_path: Path | None,
    out_npz: Path,
) -> dict[str, Any]:
    """Extract per-residue Cα coordinates/pLDDT, chain boundaries, PAE, and distance map into ``viz_data.npz``."""
    payload = bench_driver._extract_model_structure_payload(model_name, batch, out)
    xyz = payload["xyz"][top_sample]       # [A, 3]
    plddt = payload["plddt"][top_sample]   # [A]
    tok_idx = payload["tok_idx"]           # [A]
    atom_names = payload["atom_names"]     # list[str]
    valid_mask = payload["valid_tok_mask"]
    n_tok = int(payload["asym_tok"].shape[0])

    tok_meta, _n_real = bench_driver.resolve_token_metadata(payload, fold_input_path)

    # Pick exact CA atom per valid token when present; fall back to representative atom for non-protein/synthetic.
    ca_for_tok: dict[int, int] = {}
    first_for_tok: dict[int, int] = {}
    for a_i, t in enumerate(tok_idx):
        ti = int(t)
        if ti < 0 or ti >= n_tok or not bool(valid_mask[ti]):
            continue
        if ti not in first_for_tok:
            first_for_tok[ti] = a_i
        if atom_names[a_i] == "CA" and ti not in ca_for_tok:
            ca_for_tok[ti] = a_i

    chosen_tokens = sorted(first_for_tok)
    rep_atoms = [ca_for_tok.get(t, first_for_tok[t]) for t in chosen_tokens]
    ca_coords = xyz[rep_atoms].astype(np.float32) if rep_atoms else np.zeros((0, 3), dtype=np.float32)
    ca_plddt = plddt[rep_atoms].astype(np.float32) if rep_atoms else np.zeros((0,), dtype=np.float32)
    ca_chains = np.array([tok_meta[t][0] for t in chosen_tokens], dtype=str)
    ca_res_idx = np.array(
        [int(m.group()) if (m := re.match(r"-?\d+", tok_meta[t][2])) else (i + 1) for i, t in enumerate(chosen_tokens)],
        dtype=np.int32,
    )
    breaks = [i for i in range(1, len(ca_chains)) if ca_chains[i] != ca_chains[i - 1]]
    chain_breaks = np.array(breaks, dtype=np.int32)

    pae_raw = _extract_pae_map(model_name, batch, out, top_sample)
    if pae_raw is not None:
        pae_map, pae_stride = _downsample_2d(pae_raw, max_dim=512)
        has_pae = np.array([1], dtype=np.int32)
    else:
        pae_map = np.zeros((0, 0), dtype=np.float32)
        pae_stride = 1
        has_pae = np.array([0], dtype=np.int32)

    # Compute Cα distance map at bounded resolution using block averaging consistent with PAE downsampling.
    n_res = int(ca_coords.shape[0])
    dist_stride = max(1, int(math.ceil(n_res / 512.0))) if n_res > 512 else 1
    if dist_stride > 1:
        m_d = n_res // dist_stride
        sub_ca = ca_coords[: m_d * dist_stride].reshape(m_d, dist_stride, 3).mean(axis=1) if m_d > 0 else ca_coords[:1]
    else:
        sub_ca = ca_coords
    if sub_ca.size > 0:
        diff = sub_ca[:, None, :] - sub_ca[None, :, :]
        dist_map = np.sqrt((diff * diff).sum(axis=-1)).astype(np.float32)
    else:
        dist_map = np.zeros((0, 0), dtype=np.float32)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        ca_coords=ca_coords,
        ca_plddt=ca_plddt,
        ca_chains=ca_chains,
        ca_res_idx=ca_res_idx,
        chain_breaks=chain_breaks,
        has_pae=has_pae,
        pae_map=pae_map,
        pae_stride=np.array([pae_stride], dtype=np.int32),
        dist_map=dist_map,
        dist_stride=np.array([dist_stride], dtype=np.int32),
    )

    unique_chains = list(dict.fromkeys(ca_chains.tolist()))
    mean_plddt = float(ca_plddt.mean()) if n_res else 0.0
    pct_70 = float((ca_plddt >= 70.0).mean() * 100.0) if n_res else 0.0
    pct_90 = float((ca_plddt >= 90.0).mean() * 100.0) if n_res else 0.0
    return {
        "residues": n_res,
        "chains": unique_chains,
        "mean_plddt": round(mean_plddt, 3),
        "pct_plddt_ge_70": round(pct_70, 2),
        "pct_plddt_ge_90": round(pct_90, 2),
        "has_pae": bool(int(has_pae[0])),
        **_scalar_confidence(model_name, out, top_sample, n_chains=len(unique_chains)),
    }


# ------------------------------------------------------------------ CLI & Main


def _resolve_workload(args) -> dict[str, int]:
    dflt = bench_driver.WORKLOAD_DEFAULTS[args.model]
    return {
        "recycles": dflt["recycles"] if args.recycles is None else int(args.recycles),
        "steps": dflt["steps"] if args.steps is None else int(args.steps),
        "samples": dflt["samples"] if args.samples is None else int(args.samples),
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input",
        type=Path,
        help="Input file or prepared directory (.fasta/.fa/.faa, AF3 .json, .pkl.zst, .npz, or dir)",
    )
    src.add_argument("--sequence", type=str, help="Raw protein sequence (separate multimer chains with ':')")
    src.add_argument(
        "--pdb-id",
        type=str,
        help="Fetch protein-only standard-residue biological assembly 1 from RCSB PDB into <out>/prep",
    )
    src.add_argument("--synthetic", action="store_true", help="Run on a deterministic synthetic batch (offline smoke test)")
    p.add_argument("--tokens", type=int, default=32, help="Token count when --synthetic is set")
    p.add_argument("--name", type=str, default=None, help="Optional target label for files and figure headers")
    p.add_argument("--model", default="af3", choices=e2e_driver.MODELS, help="Model family")
    p.add_argument(
        "--arm",
        default="resfold_mxfp8_tiered",
        choices=sorted(e2e_driver.ARM_SPECS),
        help="Precision/residency arm",
    )
    p.add_argument("--seeds", nargs="+", default=["1"], help="Integer seeds (comma- or space-separated)")
    p.add_argument(
        "--msa-mode",
        default="query-only",
        choices=("query-only", "colabfold"),
        help="MSA source when starting from FASTA, --sequence, JSON, or --pdb-id",
    )
    p.add_argument("--colabfold-cache", type=Path, default=None, help="Optional ColabFold MSA cache directory")
    p.add_argument(
        "--featurizer-python",
        type=Path,
        default=None,
        help="Optional Python executable containing AF3/Boltz-2/OpenFold3 featurization dependencies",
    )
    p.add_argument("--prep-only", action="store_true", help="Prepare fold input and batch files without running inference")
    p.add_argument("--weights", type=Path, default=None, help="Checkpoint weights path override")
    p.add_argument("--release", default=OF3_DEFAULT_RELEASE.name, choices=sorted(OF3_RELEASES))
    p.add_argument("--recycles", type=int, default=None, help="Override model-default recycles (af3=10, b2/of3=3)")
    p.add_argument("--steps", type=int, default=None, help="Override model-default diffusion steps (200)")
    p.add_argument("--samples", type=int, default=None, help="Override model-default diffusion samples (5)")
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "triton", "cute"))
    p.add_argument("--r-cut", type=float, default=DEFAULT_CONTACT_RADIUS)
    p.add_argument("--sigma-cut", type=float, default=DEFAULT_SIGMA_CUT)
    p.add_argument("--res-keep-frac", type=float, default=None)
    p.add_argument("--tier-int4-frac", type=float, default=DEFAULT_TIER_INT4_FRAC)
    p.add_argument("--tier-u2-3d-frac", type=float, default=DEFAULT_TIER_U2_3D_FRAC)
    p.add_argument("--reference", type=Path, default=None, help="Optional experimental .cif reference for viz overlay")
    p.add_argument("--viz", action="store_true", help="Generate PNG/PDF plots and interactive HTML viewer after folding")
    p.add_argument("--out", type=Path, required=True, help="Output directory")
    p.add_argument("--dry-run", action="store_true", help="Print resolved input plan without running featurizer or model")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        seeds = _parse_seeds(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    wl = _resolve_workload(args)
    args.recycles = wl["recycles"]
    args.steps = wl["steps"]
    args.samples = wl["samples"]
    min_tok = 4 if args.synthetic else 1
    if args.tokens < min_tok:
        parser.error(f"--tokens must be >= {min_tok}")
    if args.recycles < 0:
        parser.error("--recycles must be >= 0")
    if args.steps < 2:
        parser.error("--steps must be >= 2")
    if args.samples < 1:
        parser.error("--samples must be >= 1")
    if args.band_rows < 1 or args.trimul_band < 1:
        parser.error("--band-rows and --trimul-band must be >= 1")
    if args.prep_only and args.synthetic:
        parser.error("--prep-only cannot be combined with --synthetic")

    input_kind = "synthetic"
    resolved_ref = args.reference
    resolved_fold_input: Path | None = None
    existing_batches: dict[int, Path] = {}
    target_name = args.name or "resfold_target"
    raw_fold_doc: dict[str, Any] | None = None

    if args.synthetic:
        target_name = _clean_name(args.name or f"synthetic_n{args.tokens}")
    elif args.sequence is not None:
        input_kind = "sequence"
        chains = parse_sequence_spec(args.sequence)
        target_name = _clean_name(args.name or "custom_seq")
        raw_fold_doc = build_fold_input_from_chains(
            chains, name=target_name, seeds=seeds, query_only_msa=(args.msa_mode == "query-only")
        )
    elif args.pdb_id is not None:
        input_kind = "pdb_id"
        pdb_u = args.pdb_id.strip().upper()
        target_name = _clean_name(args.name or pdb_u.lower())
    else:
        assert args.input is not None
        in_path = args.input
        if not in_path.exists():
            raise FileNotFoundError(f"input path does not exist: {in_path}")
        input_kind = _detect_input_kind(in_path, args.model)
        if input_kind == "prepared_dir":
            prep_summary_path = in_path / "prep_summary.json"
            if prep_summary_path.is_file():
                prep_doc = json.loads(prep_summary_path.read_text(encoding="utf-8"))
                prep_model = prep_doc.get("model")
                if prep_model and prep_model != args.model:
                    raise ValueError(
                        f"{prep_summary_path} was prepared for --model {prep_model}, cannot run --model {args.model}"
                    )
                batches_map = prep_doc.get("batches") or {}
                for s in seeds:
                    raw_b = batches_map.get(str(s))
                    if not raw_b:
                        raise FileNotFoundError(
                            f"{prep_summary_path} has no prepared batch for seed {s}"
                        )
                    bp = Path(raw_b)
                    if not bp.is_file():
                        raise FileNotFoundError(f"missing batch referenced by {prep_summary_path}: {bp}")
                    existing_batches[int(s)] = bp
                if prep_doc.get("fold_input"):
                    cand_fi = Path(prep_doc["fold_input"])
                    if cand_fi.is_file():
                        resolved_fold_input = cand_fi
                if resolved_ref is None and prep_doc.get("reference_cif"):
                    cand_rc = Path(prep_doc["reference_cif"])
                    if cand_rc.is_file():
                        resolved_ref = cand_rc
                target_name = _clean_name(args.name or str(prep_doc.get("target") or in_path.name))
            else:
                spec = bench_driver._case_from_dir(in_path)
                if spec is None:
                    # Fallback when source_meta.json/n<N> isn't present in an arbitrary run directory.
                    meta_jsons = {
                        "prep_summary.json",
                        "run_summary.json",
                        "manifest.json",
                        "source_meta.json",
                        "batch.json",
                    }
                    json_cands = [
                        p
                        for p in sorted(in_path.glob("*.json"))
                        if p.name not in meta_jsons and not p.name.endswith(".msa.json")
                    ]
                    fold_json = next(
                        (p for p in json_cands if "fold_input" in p.name), None
                    ) or next(iter(json_cands), None)
                    ref_cif = next(iter(sorted(in_path.glob("*.cif"))), None)
                    if args.model == "af3":
                        af3_root_b = in_path / "af3_batch.pkl.zst"
                        if af3_root_b.is_file():
                            existing_batches = {s: af3_root_b for s in seeds}
                        else:
                            for feat_dir in (in_path / "af3_features", in_path / "prep" / "af3_features"):
                                if feat_dir.is_dir():
                                    per_seed: dict[int, Path] = {}
                                    for s in seeds:
                                        hits = sorted(feat_dir.glob(f"*_seed-{s}_batch.pkl.zst"))
                                        if len(hits) == 1:
                                            per_seed[int(s)] = hits[0]
                                    if len(per_seed) == len(seeds):
                                        existing_batches = per_seed
                                        break
                    else:
                        existing = in_path / args.model / "batch.npz"
                        if existing.is_file():
                            existing_batches = {s: existing for s in seeds}
                    resolved_fold_input = fold_json
                    if resolved_ref is None and ref_cif is not None:
                        resolved_ref = ref_cif
                    target_name = _clean_name(args.name or in_path.name)
                else:
                    bpath = spec.batch_for(args.model)
                    if bpath is not None and bpath.is_file():
                        existing_batches = {s: bpath for s in seeds}
                    resolved_fold_input = spec.fold_input
                    if resolved_ref is None and spec.reference_cif is not None:
                        resolved_ref = spec.reference_cif
                    target_name = _clean_name(args.name or spec.name)
            if not existing_batches:
                if resolved_fold_input is None or not resolved_fold_input.is_file():
                    raise FileNotFoundError(
                        f"prepared directory {in_path} has neither a {args.model} batch nor fold_input.json"
                    )
                raw_fold_doc = normalize_fold_input_json(
                    resolved_fold_input,
                    query_only_msa=(args.msa_mode == "query-only"),
                    seeds=seeds,
                    name_override=target_name,
                )
        elif input_kind in ("batch_pkl_zst", "batch_npz"):
            existing_batches = {s: in_path for s in seeds}
            target_name = _clean_name(args.name or in_path.stem.removesuffix("_batch").removesuffix(".pkl"))
        elif input_kind == "fasta":
            chains = parse_fasta(in_path.read_text(encoding="utf-8"))
            target_name = _clean_name(args.name or in_path.stem)
            raw_fold_doc = build_fold_input_from_chains(
                chains, name=target_name, seeds=seeds, query_only_msa=(args.msa_mode == "query-only")
            )
        else:
            target_name = _clean_name(args.name or in_path.stem)
            raw_fold_doc = normalize_fold_input_json(
                in_path,
                query_only_msa=(args.msa_mode == "query-only"),
                seeds=seeds,
                name_override=args.name,
            )

    if args.dry_run:
        preview = {
            "schema_version": SCHEMA_VERSION,
            "target": target_name,
            "input_kind": input_kind,
            "model": args.model,
            "arm": args.arm,
            "seeds": seeds,
            "msa_mode": args.msa_mode,
            "workload": {**wl, "band_rows": args.band_rows, "trimul_band": args.trimul_band},
            "device": args.device,
            "backend": args.backend,
            "existing_batches": {str(k): str(v) for k, v in existing_batches.items()},
            "reference_cif": str(resolved_ref) if resolved_ref else None,
            "viz": bool(args.viz),
            "out": str(args.out),
        }
        print(json.dumps(preview, indent=2, sort_keys=True))
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    prep_dir = args.out / "prep"

    if input_kind == "pdb_id":
        assert args.pdb_id is not None
        pdb_u = args.pdb_id.strip().upper()
        fetch_script = REPO / "benchmarks" / "inputs" / "fetch_pdb_assembly.py"
        _run_subprocess(
            [sys.executable, str(fetch_script), "--pdb-id", pdb_u, "--min-tokens", "1",
             "--seeds", *[str(s) for s in seeds], "--out", str(prep_dir / "source")],
            step_name="fetch_pdb_assembly",
        )
        raw_src = prep_dir / "source" / "raw" / f"{pdb_u.lower()}.json"
        if resolved_ref is None:
            cand_cif = prep_dir / "source" / f"{pdb_u.lower()}-assembly1.cif"
            if cand_cif.is_file():
                resolved_ref = cand_cif
        raw_fold_doc = normalize_fold_input_json(
            raw_src,
            query_only_msa=(args.msa_mode == "query-only"),
            seeds=seeds,
            name_override=target_name,
        )

    if raw_fold_doc is not None and not existing_batches:
        raw_json = prep_dir / "raw" / f"{_clean_name(target_name)}.json"
        bench_driver._write_json_atomic(raw_json, raw_fold_doc)
        existing_batches, resolved_fold_input = _prepare_real_batches(
            args=args,
            raw_fold_json=raw_json,
            prep_dir=prep_dir,
            target_name=target_name,
            seeds=seeds,
        )

    if args.prep_only:
        prep_summary = {
            "schema_version": SCHEMA_VERSION,
            "status": "prepared",
            "target": target_name,
            "model": args.model,
            "fold_input": str(resolved_fold_input) if resolved_fold_input else None,
            "batches": {str(k): str(v) for k, v in existing_batches.items()},
            "reference_cif": str(resolved_ref) if resolved_ref else None,
        }
        bench_driver._write_json_atomic(args.out / "prep_summary.json", prep_summary)
        print(f"prepared {target_name} ({args.model}) -> {args.out / 'prep_summary.json'}")
        return 0

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for --device cuda")
    backend = ("triton" if device.type == "cuda" else "torch") if args.backend == "auto" else args.backend
    if backend in ("triton", "cute") and device.type != "cuda":
        raise RuntimeError(f"--backend {backend} requires CUDA")
    if backend == "cute":
        if args.model != "af3" or args.arm == "control_bf16":
            raise RuntimeError(
                f"--backend cute supports only af3 with resfold arms (got {args.model}/{args.arm})"
            )
        cap = torch.cuda.get_device_capability(device)
        if cap != (9, 0):
            raise RuntimeError(f"--backend cute requires a Hopper SM90 CUDA device, got SM{cap[0]}{cap[1]}")
    args.backend = backend

    arm = e2e_driver.ARM_SPECS[args.arm]
    weights_path = e2e_driver._resolve_weights_path(args.model, args.weights, synthetic=args.synthetic)
    if not args.synthetic and weights_path is None:
        raise FileNotFoundError(
            f"real inference requires --weights or the model weights env var for {args.model}"
        )
    args.seed = seeds[0]
    params, config = e2e_driver._load_model_params(args, device, weights_path)

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    top_model_cif = args.out / "top_model.cif"
    viz_npz = args.out / "viz_data.npz"
    all_ranking_rows: list[tuple[int, int, float]] = []
    seed_records: list[dict[str, Any]] = []
    best_payload: dict[str, Any] | None = None
    best_conf_meta: dict[str, Any] | None = None

    for idx_s, seed in enumerate(seeds):
        if idx_s > 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        run_args = argparse.Namespace(**vars(args))
        run_args.seed = int(seed)
        if args.synthetic:
            if args.model == "af3":
                batch = e2e_driver._synthetic_af3_batch(args.tokens, seed=seed)
            elif args.model == "boltz2":
                batch = e2e_driver._synthetic_boltz2_batch(args.tokens, seed=seed)
            else:
                batch = e2e_driver._synthetic_of3_batch(args.tokens, seed=seed)
            batch = e2e_driver._place_batch(args.model, batch, device)
            n_tok = int(args.tokens)
        else:
            batch_path = existing_batches[int(seed)]
            batch, n_tok, _ = e2e_driver._load_batch_from_path(args.model, batch_path, device)

        t0 = time.perf_counter()
        out, telemetry, tracker, plan_dict = bench_driver._execute_one_forward(
            args.model, params, config, batch, arm, run_args, device
        )
        wall_s = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(args.model, out)
        checks, passed = bench_driver._verify_cell_arm(arm, args.steps, coords, telemetry)
        if not checks["coords_finite"] or not passed:
            raise RuntimeError(f"inference verification failed for seed {seed}: {checks}")

        struct_info = bench_driver.write_predicted_structures(
            model_name=args.model,
            case_name=target_name,
            seed=int(seed),
            batch=batch,
            out=out,
            structures_dir=args.out / "structures",
            fold_input_path=resolved_fold_input,
        )
        phases_norm = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        allocs = [float(v["peak_allocated_gib"]) for v in phases_norm.values() if v.get("peak_allocated_gib") is not None]
        resvs = [float(v["peak_reserved_gib"]) for v in phases_norm.values() if v.get("peak_reserved_gib") is not None]
        top_sample = int(struct_info["top_sample"])
        raw_score = struct_info["ranking_score"]
        score = float(raw_score) if (raw_score is not None and math.isfinite(float(raw_score))) else 0.0
        top_cif_seed = Path(struct_info["sample_cifs"][top_sample])

        with Path(struct_info["ranking_csv"]).open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                row_score = float(row["ranking_score"])
                all_ranking_rows.append((int(row["seed"]), int(row["sample"]), row_score if math.isfinite(row_score) else 0.0))

        seed_rec = {
            "seed": int(seed),
            "tokens": int(struct_info["real_tokens"]),
            "bucket_tokens": int(n_tok),
            "wall_s": wall_s,
            "phase_seconds": {k: v.get("seconds") for k, v in phases_norm.items()},
            "memory": {
                "peak_allocated_gib": round(max(allocs), 6) if allocs else None,
                "peak_reserved_gib": round(max(resvs), 6) if resvs else None,
            },
            "phase_memory": {
                k: {"peak_allocated_gib": v.get("peak_allocated_gib"), "peak_reserved_gib": v.get("peak_reserved_gib")}
                for k, v in phases_norm.items()
            },
            "memory_plan": plan_dict,
            "top_sample": top_sample,
            "ranking_score": score,
            "ranking_metric": struct_info["ranking_metric"],
            "top_cif": str(top_cif_seed),
            "diffusion_telemetry": telemetry or None,
        }
        seed_records.append(seed_rec)
        # Extract viz bundle and copy top CIF immediately so batch/out tensors are freed after each seed.
        if best_payload is None or score > float(best_payload["score"]):
            shutil.copy2(top_cif_seed, top_model_cif)
            best_conf_meta = extract_viz_bundle(
                model_name=args.model,
                batch=batch,
                out=out,
                top_sample=top_sample,
                fold_input_path=resolved_fold_input,
                out_npz=viz_npz,
            )
            best_payload = {"score": score, "seed": int(seed), "top_sample": top_sample, "rec": seed_rec}

        del out, batch, coords

    assert best_payload is not None and best_conf_meta is not None
    # Rewrite merged ranking CSV sorted descending across all seeds.
    struct_root = args.out / "structures" / target_name
    merged_csv = struct_root / f"{target_name}_ranking_scores.csv"
    all_ranking_rows.sort(key=lambda r: r[2], reverse=True)
    with merged_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed", "sample", "ranking_score"])
        for s_v, smp_v, sc_v in all_ranking_rows:
            w.writerow([s_v, smp_v, f"{sc_v:.6f}"])

    best_rec = best_payload["rec"]
    conf_meta = best_conf_meta
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "ok",
        "resfold_commit": e2e_driver._git_commit(),
        "target": target_name,
        "input_kind": input_kind,
        "model": args.model,
        "arm": args.arm,
        "backend": backend,
        "device": str(device),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "tokens": best_rec["tokens"],
        "bucket_tokens": best_rec["bucket_tokens"],
        "residues": conf_meta["residues"],
        "chains": conf_meta["chains"],
        "workload": {**wl, "band_rows": args.band_rows, "trimul_band": args.trimul_band, "seeds": seeds},
        "best_seed": best_payload["seed"],
        "best_sample": best_payload["top_sample"],
        "ranking_score": round(float(best_payload["score"]), 5),
        "ranking_metric": best_rec["ranking_metric"],
        "confidence": conf_meta,
        "wall_s": best_rec["wall_s"],
        "phase_seconds": best_rec["phase_seconds"],
        "memory": best_rec["memory"],
        "phase_memory": best_rec["phase_memory"],
        "memory_plan": best_rec["memory_plan"],
        "top_cif": str(top_model_cif),
        "ranking_csv": str(merged_csv),
        "viz_data_npz": str(viz_npz),
        "reference_cif": str(resolved_ref) if resolved_ref else None,
        "seeds_summary": seed_records,
    }
    summary_path = args.out / "run_summary.json"
    bench_driver._write_json_atomic(summary_path, summary)
    print(
        f"folded {target_name} ({args.model}/{args.arm}, {best_rec['tokens']} tokens, "
        f"mean pLDDT={conf_meta['mean_plddt']:.1f}) -> {top_model_cif}"
    )

    if args.viz:
        from benchmarks.figures import viz_folding_result

        viz_argv = ["--run-dir", str(args.out), "--out-dir", str(args.out / "viz")]
        if resolved_ref is not None and resolved_ref.is_file():
            viz_argv.extend(["--reference", str(resolved_ref)])
        viz_rc = viz_folding_result.main(viz_argv)
        if viz_rc != 0:
            return viz_rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
