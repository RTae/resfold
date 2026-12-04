"""Official unmodified BioNeMo Inference Runtime (BioIR v0.2.2) baseline runner for Boltz-2 and OpenFold3."""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import math
import os
import random
import re
import sys
import tempfile
from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.official_baseline._common import (  # noqa: E402
    EXIT_ERROR,
    EXIT_NONFINITE,
    EXIT_OK,
    OFFICIAL_SOURCES,
    CudaMeasurement,
    classify_exception,
    file_sha256,
    first_line_of,
    gpu_identity_from_torch,
    has_output_conflict,
    refuse_existing_dir,
    resolve_source_dir,
    restore_tensors,
    short_tmp_dir,
    snapshot_tensors,
    timing_summary,
    unified_memory_block,
    unified_record,
    unified_status,
    write_json_atomic,
)

MODEL_SOURCES: dict[str, str] = {
    "boltz2": "boltz-2",
    "openfold3": "openfold3",
}
OFFICIAL_KEYS: dict[str, str] = {
    "boltz2": "bioir_boltz2",
    "openfold3": "bioir_openfold3",
}

DEFAULT_BIOIR_REPO = Path(os.environ.get("BIOIR_REPO", str(REPO / "benchmarks-models" / "bioir")))
DEFAULT_B2_WEIGHTS_DIR = Path(os.environ.get("B2_WEIGHTS_DIR", "/mnt/fuse4_data/tae/weights/bench_v2/boltz2"))
DEFAULT_OF3_WEIGHTS_DIR = Path(
    os.environ.get("OF3_WEIGHTS_DIR", "/mnt/fuse4_data/tae/weights/bench_v2/openfold3")
)
DEFAULT_BOLTZ_CCD_PATH = Path(
    os.environ.get("BOLTZ_CCD_PATH", "/mnt/fuse4_data/tae/bioir-two-models-20261005-v011/assets/ccd.pkl")
)

_CHAIN_ID_RE = re.compile(r"^[A-Za-z0-9]{1,4}$")
_NON_SAMPLE_KEYS = frozenset({"masks", "token_masks"})
_BOLTZ2_SAMPLE_KEYS = frozenset(
    {
        "coords",
        "plddt",
        "confidence_score",
        "ptm",
        "iptm",
        "complex_plddt",
        "complex_iplddt",
        "complex_pde",
        "complex_ipde",
        "ligand_iptm",
        "protein_iptm",
        "pae",
        "pde",
    }
)
_OPENFOLD3_SAMPLE_NDIMS: dict[str, int] = {
    "atom_positions_predicted": 4,
    "plddt_logits": 4,
    "valid_frame_mask": 3,
    "pae_logits": 5,
    "pae": 4,
    "ptm": 2,
    "iptm": 2,
    "pde_logits": 5,
    "pde": 4,
}


def source_for_model(model_family: str) -> dict[str, Any]:
    """Return OFFICIAL_SOURCES metadata entry for a supported BioIR model family."""
    key = OFFICIAL_KEYS.get(model_family)
    if key is None:
        raise ValueError(f"Unsupported BioIR model family: {model_family!r}")
    return OFFICIAL_SOURCES[key]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("boltz2", "openfold3"), required=True, help="Target BioIR model")
    parser.add_argument("--input-yaml", type=Path, default=None, help="Native Boltz-2 YAML input")
    parser.add_argument("--query-json", type=Path, default=None, help="Native OpenFold3 query JSON input")
    parser.add_argument("--fold-input", type=Path, default=None, help="Shared AlphaFold 3 fold_input.json")
    parser.add_argument("--weights-dir", type=Path, default=None, help="Offline checkpoint directory")
    parser.add_argument(
        "--ccd-path",
        type=Path,
        default=None,
        help="Offline CCD file (Boltz-2 ccd.pkl or OpenFold3 components.bcif)",
    )
    parser.add_argument("--mol-dir", type=Path, default=None, help="Boltz-2 offline mols/ directory")
    parser.add_argument("--bioir-repo", type=Path, default=None, help="Official bioir git checkout")
    parser.add_argument("--out-dir", type=Path, required=True, help="Empty or non-existent output folder")
    parser.add_argument("--target", required=True, help="Target identifier, e.g. L1 or 8TU1_n2048")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--precision", choices=("bf16-mixed", "32-true"), default="bf16-mixed")
    parser.add_argument("--recycles", type=int, default=3)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--cuda-graph", choices=("auto", "off"), default="auto")
    parser.add_argument("--frame-reuse", choices=("auto", "exact"), default="auto")
    parser.add_argument("--compact-confidence", type=int, choices=(0, 1), default=1)
    parser.add_argument("--warmup", type=int, choices=(0, 1), default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--allocator", choices=("default", "expandable"), default="default")
    parser.add_argument("--allow-unpinned", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    provided = [
        name
        for name, val in (
            ("--input-yaml", args.input_yaml),
            ("--query-json", args.query_json),
            ("--fold-input", args.fold_input),
        )
        if val is not None
    ]
    if len(provided) != 1:
        parser.error("Exactly one of --input-yaml, --query-json, or --fold-input is required")
    if args.input_yaml is not None and args.model != "boltz2":
        parser.error("--input-yaml requires --model boltz2")
    if args.query_json is not None and args.model != "openfold3":
        parser.error("--query-json requires --model openfold3")
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.recycles < 0 or args.samples < 1 or args.steps < 1:
        parser.error("--recycles >= 0, --samples >= 1, and --steps >= 1 are required")
    return args


def _configure_allocator_and_caches(args: argparse.Namespace, cache_root: Path) -> None:
    os.environ.pop("PYTORCH_ALLOC_CONF", None)
    if args.allocator == "default":
        os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    else:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    cuda_cache = cache_root / "cuda"
    triton_cache = cache_root / "triton"
    xdg_cache = cache_root / "xdg"
    tmp_dir = short_tmp_dir(cache_root)
    for folder in (cuda_cache, triton_cache, xdg_cache):
        folder.mkdir(parents=True, exist_ok=True)
    os.environ["CUDA_CACHE_PATH"] = str(cuda_cache)
    os.environ["TRITON_CACHE_DIR"] = str(triton_cache)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TMPDIR"] = str(tmp_dir)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    tempfile.tempdir = str(tmp_dir)


def _normalize_chain_ids(raw: Any, label: str) -> list[str]:
    ids = [raw] if isinstance(raw, str) else list(raw or [])
    if not ids:
        raise ValueError(f"Missing chain IDs on {label}")
    out: list[str] = []
    for cid in ids:
        cid_s = str(cid)
        if not _CHAIN_ID_RE.fullmatch(cid_s):
            raise ValueError(f"Chain ID {cid_s!r} on {label} must match ^[A-Za-z0-9]{{1,4}}$")
        out.append(cid_s)
    return out


def _register_chain_ids(seen: set[str], chain_ids: list[str], label: str) -> None:
    for cid in chain_ids:
        if cid in seen:
            raise ValueError(f"Duplicate chain ID {cid!r} on {label}")
        seen.add(cid)


def _resolve_a3m_path(raw_path: str | Path, base_dir: Path, label: str) -> str:
    path = Path(raw_path)
    if not path.is_absolute():
        path = base_dir / path
    path = path.resolve()
    if path.suffix.lower() != ".a3m":
        raise ValueError(f"BioIR only supports .a3m MSAs for {label}, got {path}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing MSA file for {label}: {path}")
    return str(path)


def _inline_query_a3m(chain_id: str, sequence: str) -> dict[str, str]:
    return {"content": f">{chain_id}\n{sequence}\n", "format": "a3m"}


def _parse_yaml_scalar(raw: str) -> Any:
    text = raw.strip()
    if not text or text in ("null", "~"):
        return None
    if text in ("true", "True"):
        return True
    if text in ("false", "False"):
        return False
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        return [_parse_yaml_scalar(part) for part in inner.split(",")] if inner else []
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def _load_yaml_fallback(raw_text: str) -> Any:
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    tokens: list[tuple[int, str]] = []
    for raw_line in raw_text.splitlines():
        line = re.sub(r"\s+#.*$", "", raw_line).rstrip()
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        tokens.append((indent, line.strip()))

    def parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return None, idx
        indent, content = tokens[idx]
        if content.startswith("- "):
            items: list[Any] = []
            while idx < len(tokens) and tokens[idx][0] == indent and tokens[idx][1].startswith("- "):
                item_str = tokens[idx][1][2:].strip()
                if not item_str:
                    val, idx = parse_block(idx + 1, indent + 1)
                    items.append(val)
                elif ":" in item_str:
                    k, _, v = item_str.partition(":")
                    entry: dict[str, Any] = {}
                    k = k.strip()
                    v = v.strip()
                    if v:
                        entry[k] = _parse_yaml_scalar(v)
                        idx += 1
                    else:
                        sub, idx = parse_block(idx + 1, indent + 1)
                        entry[k] = sub
                    if idx < len(tokens) and tokens[idx][0] > indent:
                        rest, idx = parse_block(idx, indent + 1)
                        if isinstance(rest, dict):
                            entry.update(rest)
                    items.append(entry)
                else:
                    items.append(_parse_yaml_scalar(item_str))
                    idx += 1
            return items, idx

        mapping: dict[str, Any] = {}
        while idx < len(tokens) and tokens[idx][0] == indent and not tokens[idx][1].startswith("- "):
            k, _, v = tokens[idx][1].partition(":")
            key = k.strip()
            val_str = v.strip()
            if val_str:
                mapping[key] = _parse_yaml_scalar(val_str)
                idx += 1
            else:
                sub, idx = parse_block(idx + 1, indent + 1)
                mapping[key] = sub
        return mapping, idx

    parsed, _ = parse_block(0, 0)
    return parsed


def _parse_boltz_yaml(input_yaml: Path) -> dict[str, Any]:
    path = input_yaml.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing Boltz-2 YAML input: {path}")
    raw_text = path.read_text(encoding="utf-8")
    try:
        import yaml

        payload = yaml.safe_load(raw_text)
    except ImportError:
        payload = _load_yaml_fallback(raw_text)
    if not isinstance(payload, dict) or payload.get("version") not in (None, 1):
        raise ValueError(f"Unsupported Boltz-2 YAML format in {path}")
    for unsupported in ("constraints", "affinity", "properties", "templates"):
        if payload.get(unsupported):
            raise ValueError(f"BioIR adapter does not support top-level {unsupported!r} in {path}")

    raw_seqs = payload.get("sequences")
    if not isinstance(raw_seqs, list) or not raw_seqs:
        raise ValueError(f"Boltz-2 YAML {path} has no sequences")

    polymers: list[dict[str, Any]] = []
    msa_files: list[str] = []
    seen_chains: set[str] = set()

    for idx, entry in enumerate(raw_seqs):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"Malformed sequence entry #{idx} in {path}")
        kind, entity = next(iter(entry.items()))
        if not isinstance(entity, dict):
            raise ValueError(f"Malformed entity payload in {path}")
        label = f"{kind}[{idx}]"
        chain_ids = _normalize_chain_ids(entity.get("id"), label)
        _register_chain_ids(seen_chains, chain_ids, label)

        for unsupported in ("modifications", "cyclic", "templates"):
            if entity.get(unsupported):
                raise ValueError(f"BioIR adapter does not support {unsupported!r} on {chain_ids}")

        if kind in ("protein", "rna", "dna"):
            seq = str(entity.get("sequence") or "").strip()
            if not seq:
                raise ValueError(f"Empty sequence on {kind} {chain_ids}")
            msas: list[dict[str, str]] = []
            msa_val = entity.get("msa")
            if msa_val is None or str(msa_val).strip().lower() == "empty":
                if kind == "protein":
                    msas.append(_inline_query_a3m(chain_ids[0], seq))
            else:
                resolved = _resolve_a3m_path(str(msa_val), path.parent, label)
                msas.append({"path": resolved, "format": "a3m"})
                msa_files.append(resolved)
            polymers.append(
                {
                    "polymer_type": kind,
                    "chain_id": chain_ids,
                    "sequence": seq,
                    "msas": msas,
                    "paired_msas": [],
                }
            )
        elif kind == "ligand":
            has_ccd = entity.get("ccd") is not None
            has_smiles = entity.get("smiles") is not None
            if has_ccd == has_smiles:
                raise ValueError(f"Ligand {chain_ids} must define exactly one of 'ccd' or 'smiles'")
            if has_ccd:
                ccd_raw = entity["ccd"]
                ccd_list = [ccd_raw] if isinstance(ccd_raw, str) else list(ccd_raw)
                ccd_seq = "_".join(str(code).removeprefix("CCD_") for code in ccd_list if str(code))
                if not ccd_seq:
                    raise ValueError(f"Empty CCD code on ligand {chain_ids}")
                polymers.append(
                    {
                        "polymer_type": "ccd_ligand",
                        "chain_id": chain_ids,
                        "sequence": ccd_seq,
                        "msas": [],
                        "paired_msas": [],
                    }
                )
            else:
                smiles = str(entity["smiles"]).strip()
                if not smiles:
                    raise ValueError(f"Empty SMILES on ligand {chain_ids}")
                polymers.append(
                    {
                        "polymer_type": "smiles_ligand",
                        "chain_id": chain_ids,
                        "sequence": smiles,
                        "msas": [],
                        "paired_msas": [],
                    }
                )
        else:
            raise ValueError(f"Unsupported Boltz-2 entity kind {kind!r} in {path}")

    return {
        "input_id": path.stem,
        "source_path": str(path),
        "source_format": "boltz_yaml",
        "polymers": polymers,
        "msa_files": sorted(set(msa_files)),
    }


def _parse_of3_query(query_json: Path) -> dict[str, Any]:
    path = query_json.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing OpenFold3 query JSON: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    queries = payload.get("queries") if isinstance(payload, dict) else None
    if not isinstance(queries, dict) or len(queries) != 1:
        raise ValueError(f"Expected exactly 1 query in {path}")
    query_id, qspec = next(iter(queries.items()))
    if not isinstance(qspec, dict):
        raise ValueError(f"Malformed query entry {query_id!r} in {path}")
    if qspec.get("use_templates"):
        raise ValueError(f"BioIR adapter does not support templates on OpenFold3 query {query_id!r}")
    if qspec.get("covalent_bonds"):
        raise ValueError(f"BioIR adapter does not support covalent_bonds on query {query_id!r}")

    use_msas = qspec.get("use_msas", True)
    use_main = bool(qspec.get("use_main_msas", True)) and bool(use_msas)
    use_paired = bool(qspec.get("use_paired_msas", False)) and bool(use_msas)

    raw_chains = qspec.get("chains")
    if not isinstance(raw_chains, list) or not raw_chains:
        raise ValueError(f"Query {query_id!r} in {path} has no chains")

    polymers: list[dict[str, Any]] = []
    msa_files: list[str] = []
    seen_chains: set[str] = set()

    for idx, chain in enumerate(raw_chains):
        if not isinstance(chain, dict):
            raise ValueError(f"Malformed chain #{idx} in {path}")
        mol_type = str(chain.get("molecule_type") or "").lower()
        label = f"{mol_type}[{idx}]"
        chain_ids = _normalize_chain_ids(chain.get("chain_ids"), label)
        _register_chain_ids(seen_chains, chain_ids, label)

        for unsupported in (
            "non_canonical_residues",
            "modifications",
            "template_entry_chain_ids",
            "template_alignment_file_path",
        ):
            if chain.get(unsupported):
                raise ValueError(f"BioIR adapter does not support {unsupported!r} on {chain_ids}")

        if mol_type in ("protein", "rna", "dna"):
            seq = str(chain.get("sequence") or "").strip()
            if not seq:
                raise ValueError(f"Empty sequence on {mol_type} {chain_ids}")
            msas: list[dict[str, str]] = []
            paired_msas: list[dict[str, str]] = []
            if use_main:
                for p in chain.get("main_msa_file_paths") or []:
                    resolved = _resolve_a3m_path(str(p), path.parent, label)
                    msas.append({"path": resolved, "format": "a3m"})
                    msa_files.append(resolved)
            if use_paired:
                for p in chain.get("paired_msa_file_paths") or []:
                    resolved = _resolve_a3m_path(str(p), path.parent, label)
                    paired_msas.append({"path": resolved, "format": "a3m"})
                    msa_files.append(resolved)
            if mol_type == "protein" and not msas:
                msas.append(_inline_query_a3m(chain_ids[0], seq))
            polymers.append(
                {
                    "polymer_type": mol_type,
                    "chain_id": chain_ids,
                    "sequence": seq,
                    "msas": msas,
                    "paired_msas": paired_msas,
                }
            )
        elif mol_type == "ligand":
            ccd_codes = chain.get("ccd_codes")
            smiles = chain.get("smiles")
            if bool(ccd_codes) == bool(smiles):
                raise ValueError(f"Ligand {chain_ids} must define exactly one of 'ccd_codes' or 'smiles'")
            if ccd_codes:
                ccd_seq = "_".join(str(c).removeprefix("CCD_") for c in ccd_codes if str(c))
                polymers.append(
                    {
                        "polymer_type": "ccd_ligand",
                        "chain_id": chain_ids,
                        "sequence": ccd_seq,
                        "msas": [],
                        "paired_msas": [],
                    }
                )
            else:
                polymers.append(
                    {
                        "polymer_type": "smiles_ligand",
                        "chain_id": chain_ids,
                        "sequence": str(smiles).strip(),
                        "msas": [],
                        "paired_msas": [],
                    }
                )
        else:
            raise ValueError(f"Unsupported OpenFold3 molecule_type {mol_type!r} in {path}")

    return {
        "input_id": str(query_id),
        "source_path": str(path),
        "source_format": "of3_query",
        "polymers": polymers,
        "msa_files": sorted(set(msa_files)),
    }


def _next_ion_chain_ids(count: int, seen: set[str]) -> list[str]:
    out: list[str] = []
    idx = 1
    while len(out) < count:
        cand = f"I{idx}"
        idx += 1
        if cand in seen:
            continue
        out.append(cand)
        seen.add(cand)
    return out


def _parse_fold_input(fold_input: Path) -> dict[str, Any]:
    path = fold_input.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing fold_input.json: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        if len(payload) != 1:
            raise ValueError(f"Expected 1 entry in fold_input list in {path}")
        payload = payload[0]
    if not isinstance(payload, dict):
        raise ValueError(f"Malformed fold_input payload in {path}")
    for unsupported in ("bondedAtomPairs", "userCCD", "userCCDPath"):
        if payload.get(unsupported):
            raise ValueError(f"BioIR adapter does not support {unsupported!r} in {path}")

    raw_seqs = payload.get("sequences")
    if not isinstance(raw_seqs, list) or not raw_seqs:
        raise ValueError(f"fold_input {path} has no sequences")

    polymers: list[dict[str, Any]] = []
    msa_files: list[str] = []
    seen_chains: set[str] = set()

    for idx, entry in enumerate(raw_seqs):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f"Malformed sequence entry #{idx} in {path}")
        kind, entity = next(iter(entry.items()))
        if not isinstance(entity, dict):
            raise ValueError(f"Malformed entity payload in {path}")
        label = f"{kind}[{idx}]"
        if entity.get("modifications") or entity.get("templates"):
            raise ValueError(f"BioIR adapter does not support modifications or templates on {label}")

        if kind in ("proteinChain", "rnaSequence", "dnaSequence"):
            ptype = {"proteinChain": "protein", "rnaSequence": "rna", "dnaSequence": "dna"}[kind]
            chain_ids = _normalize_chain_ids(entity.get("id"), label)
            _register_chain_ids(seen_chains, chain_ids, label)
            seq = str(entity.get("sequence") or "").strip()
            if not seq:
                raise ValueError(f"Empty sequence on {label}")
            msas: list[dict[str, str]] = []
            paired_msas: list[dict[str, str]] = []
            if entity.get("unpairedMsaPath"):
                resolved = _resolve_a3m_path(str(entity["unpairedMsaPath"]), path.parent, label)
                msas.append({"path": resolved, "format": "a3m"})
                msa_files.append(resolved)
            elif entity.get("unpairedMsa"):
                msas.append({"content": str(entity["unpairedMsa"]), "format": "a3m"})
            elif ptype == "protein":
                msas.append(_inline_query_a3m(chain_ids[0], seq))

            if entity.get("pairedMsaPath"):
                resolved = _resolve_a3m_path(str(entity["pairedMsaPath"]), path.parent, label)
                paired_msas.append({"path": resolved, "format": "a3m"})
                msa_files.append(resolved)
            elif entity.get("pairedMsa"):
                paired_msas.append({"content": str(entity["pairedMsa"]), "format": "a3m"})

            polymers.append(
                {
                    "polymer_type": ptype,
                    "chain_id": chain_ids,
                    "sequence": seq,
                    "msas": msas,
                    "paired_msas": paired_msas,
                }
            )
        elif kind == "ligand":
            chain_ids = _normalize_chain_ids(entity.get("id"), label)
            _register_chain_ids(seen_chains, chain_ids, label)
            ccd_codes = entity.get("ccdCodes")
            smiles = entity.get("smiles")
            if bool(ccd_codes) == bool(smiles):
                raise ValueError(f"Ligand {chain_ids} must define exactly one of ccdCodes or smiles")
            if ccd_codes:
                ccd_seq = "_".join(str(c).removeprefix("CCD_") for c in ccd_codes if str(c))
                polymers.append(
                    {
                        "polymer_type": "ccd_ligand",
                        "chain_id": chain_ids,
                        "sequence": ccd_seq,
                        "msas": [],
                        "paired_msas": [],
                    }
                )
            else:
                polymers.append(
                    {
                        "polymer_type": "smiles_ligand",
                        "chain_id": chain_ids,
                        "sequence": str(smiles).strip(),
                        "msas": [],
                        "paired_msas": [],
                    }
                )
        elif kind == "ion":
            ion_code = str(entity.get("ion") or "").removeprefix("CCD_").strip()
            if not ion_code:
                raise ValueError(f"Empty ion code on {label}")
            if entity.get("id") is not None:
                chain_ids = _normalize_chain_ids(entity["id"], label)
                _register_chain_ids(seen_chains, chain_ids, label)
            else:
                count = int(entity.get("count") or 1)
                if count < 1:
                    raise ValueError(f"Invalid ion count {count} on {label}")
                chain_ids = _next_ion_chain_ids(count, seen_chains)
            polymers.append(
                {
                    "polymer_type": "ccd_ligand",
                    "chain_id": chain_ids,
                    "sequence": ion_code,
                    "msas": [],
                    "paired_msas": [],
                }
            )
        else:
            raise ValueError(f"Unsupported fold_input entity kind {kind!r} in {path}")

    return {
        "input_id": str(payload.get("name") or path.stem),
        "source_path": str(path),
        "source_format": "fold_input",
        "polymers": polymers,
        "msa_files": sorted(set(msa_files)),
    }


def load_input_spec(
    model_family: str,
    *,
    input_yaml: Path | None = None,
    query_json: Path | None = None,
    fold_input: Path | None = None,
) -> dict[str, Any]:
    """Parse native Boltz YAML, OpenFold3 query JSON, or shared fold_input JSON into a normalized spec."""
    if input_yaml is not None:
        if model_family != "boltz2":
            raise ValueError("--input-yaml is only valid for --model boltz2")
        return _parse_boltz_yaml(input_yaml)
    if query_json is not None:
        if model_family != "openfold3":
            raise ValueError("--query-json is only valid for --model openfold3")
        return _parse_of3_query(query_json)
    if fold_input is not None:
        return _parse_fold_input(fold_input)
    raise ValueError("One of input_yaml, query_json, or fold_input must be provided")


def slice_sample_output(
    model_family: str,
    raw_output: Mapping[str, Any],
    sample_idx: int,
    num_samples: int,
) -> dict[str, Any]:
    """Slice one diffusion sample from BioIR raw output while retaining the ``S=1`` axis."""
    if num_samples < 1 or not (0 <= sample_idx < num_samples):
        raise ValueError(f"Invalid sample_idx={sample_idx} for num_samples={num_samples}")

    def _slice_pair_chains(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {k: _slice_pair_chains(v) for k, v in value.items()}
        shape = getattr(value, "shape", None)
        if shape is not None:
            if len(shape) == 2 and shape[1] == num_samples:
                return value[:, sample_idx : sample_idx + 1]
            if len(shape) == 1 and shape[0] == num_samples:
                return value[sample_idx : sample_idx + 1]
        return value

    sliced: dict[str, Any] = {}
    for key, val in raw_output.items():
        if key in _NON_SAMPLE_KEYS or val is None:
            sliced[key] = val
            continue
        shape = getattr(val, "shape", None)
        if model_family == "boltz2":
            if key == "pair_chains_iptm" and isinstance(val, Mapping):
                sliced[key] = _slice_pair_chains(val)
            elif key in _BOLTZ2_SAMPLE_KEYS and shape is not None and len(shape) >= 2 and shape[1] == num_samples:
                sliced[key] = val[:, sample_idx : sample_idx + 1]
            else:
                sliced[key] = val
        elif model_family == "openfold3":
            expected_ndim = _OPENFOLD3_SAMPLE_NDIMS.get(key)
            if (
                expected_ndim is not None
                and shape is not None
                and len(shape) == expected_ndim
                and shape[1] == num_samples
            ):
                sliced[key] = val[:, sample_idx : sample_idx + 1]
            else:
                sliced[key] = val
        else:
            raise ValueError(f"Unsupported model_family: {model_family!r}")
    return sliced


def extract_sample_ranking_score(
    model_family: str,
    raw_output: Mapping[str, Any],
    sample_idx: int,
) -> float:
    """Return BioIR's native sample selection score for sample ``sample_idx``."""
    if model_family == "boltz2":
        conf = raw_output.get("confidence_score")
        if conf is None:
            raise ValueError("Boltz2 raw_output missing 'confidence_score'")
        item = conf[0, sample_idx]
        return float(item.item() if hasattr(item, "item") else item)

    if model_family == "openfold3":
        if "plddt_logits" in raw_output and raw_output["plddt_logits"] is not None:
            try:
                from bionemo_ir.pipeline.models.openfold3.postprocessor import _plddt_per_atom

                per_atom = _plddt_per_atom(dict(raw_output))
                return float(per_atom[sample_idx].mean().item())
            except ImportError:
                import numpy as np

                logits = np.asarray(raw_output["plddt_logits"], dtype=np.float64)
                if logits.ndim == 4:
                    logits = logits[0]
                elif logits.ndim == 3:
                    logits = logits[None, :]
                elif logits.ndim == 2:
                    logits = logits[None, :]
                shifted = logits[sample_idx] - logits[sample_idx].max(axis=-1, keepdims=True)
                probs = np.exp(shifted)
                probs /= probs.sum(axis=-1, keepdims=True)
                n_bins = probs.shape[-1]
                width = 1.0 / n_bins
                centers = np.linspace(0.0, 1.0, n_bins + 1, dtype=np.float64)[:-1] + 0.5 * width
                per_atom = (probs * centers).sum(axis=-1) * 100.0
                return float(per_atom.mean())
        if "plddt" in raw_output and raw_output["plddt"] is not None:
            import numpy as np

            plddt = np.asarray(raw_output["plddt"], dtype=np.float64)
            row = plddt[0, sample_idx] if plddt.ndim >= 3 else plddt[0]
            return float(row.mean())
        raise ValueError("OpenFold3 raw_output missing 'plddt_logits' and 'plddt'")

    raise ValueError(f"Unsupported model_family: {model_family!r}")


def _resolve_weights_and_metadata(
    args: argparse.Namespace,
    *,
    must_exist: bool,
) -> dict[str, Any]:
    if args.model == "boltz2":
        weights_dir = (args.weights_dir or DEFAULT_B2_WEIGHTS_DIR).resolve()
        ckpt_path = weights_dir / "boltz2_conf.ckpt"
        mol_dir = (args.mol_dir or (weights_dir / "mols")).resolve()
        if args.ccd_path is not None:
            ccd_path = args.ccd_path.resolve()
        elif os.environ.get("BOLTZ_CCD_PATH"):
            ccd_path = Path(os.environ["BOLTZ_CCD_PATH"]).resolve()
        elif (weights_dir / "ccd.pkl").is_file():
            ccd_path = (weights_dir / "ccd.pkl").resolve()
        else:
            ccd_path = DEFAULT_BOLTZ_CCD_PATH.resolve()
        if must_exist:
            if not ckpt_path.is_file():
                raise FileNotFoundError(f"Missing Boltz-2 checkpoint: {ckpt_path}")
            if not mol_dir.is_dir():
                raise FileNotFoundError(f"Missing Boltz-2 mols directory: {mol_dir}")
            if not ccd_path.is_file():
                raise FileNotFoundError(f"Missing Boltz-2 CCD file: {ccd_path}")
        return {
            "weights_dir": weights_dir,
            "ckpt_path": ckpt_path,
            "mol_dir": mol_dir,
            "ccd_path": ccd_path,
            "metadata": {"ccd_path": str(ccd_path), "mol_dir": str(mol_dir)},
        }

    weights_dir = (args.weights_dir or DEFAULT_OF3_WEIGHTS_DIR).resolve()
    ckpt_path = weights_dir / "of3-p2-155k.pt"
    ccd_path = (args.ccd_path or (weights_dir / "components.bcif")).resolve()
    if must_exist:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing OpenFold3 checkpoint: {ckpt_path}")
        if not ccd_path.is_file():
            raise FileNotFoundError(f"Missing OpenFold3 Biotite CCD file: {ccd_path}")
    return {
        "weights_dir": weights_dir,
        "ckpt_path": ckpt_path,
        "mol_dir": None,
        "ccd_path": ccd_path,
        "metadata": {},
    }


def _unwrap_exception(exc: BaseException) -> BaseException:
    cur: BaseException = exc
    seen: set[int] = {id(cur)}
    while cur.__cause__ is not None and id(cur.__cause__) not in seen:
        cur = cur.__cause__
        seen.add(id(cur))
    return cur


def _dry_plan(
    args: argparse.Namespace,
    source: dict[str, Any],
    bioir_identity: dict[str, Any],
    spec: dict[str, Any],
    assets: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dry_run": True,
        "program": source["program"],
        "model": source["model"],
        "bioir_model_source": MODEL_SOURCES[args.model],
        "target": args.target,
        "input_id": spec["input_id"],
        "input_format": spec["source_format"],
        "input_path": spec["source_path"],
        "polymers": len(spec["polymers"]),
        "msa_files": spec["msa_files"],
        "seed": args.seed,
        "precision": args.precision,
        "allocator": args.allocator,
        "recycles": args.recycles,
        "samples": args.samples,
        "steps": args.steps,
        "cuda_graph": args.cuda_graph,
        "frame_reuse": args.frame_reuse,
        "compact_confidence": bool(args.compact_confidence),
        "warmup": bool(args.warmup),
        "repeats": args.repeats,
        "out_dir": str(args.out_dir),
        "weights_path": str(assets["ckpt_path"]),
        "ccd_path": str(assets["ccd_path"]),
        "mol_dir": str(assets["mol_dir"]) if assets["mol_dir"] is not None else None,
        "official_repo": bioir_identity,
    }


def _configure_model_config(args: argparse.Namespace, torch_mod: Any) -> tuple[Any, dict[str, Any]]:
    from bionemo_ir._torch.attention_backend import (
        auto_select_pairwise_attention_backend,
        auto_select_triangle_attention_backend,
    )

    if args.model == "boltz2":
        from bionemo_ir.models.boltz2 import Boltz2

        model_config = Boltz2.get_pretrained_config("boltz-2")
    else:
        from bionemo_ir.models.openfold3 import OpenFold3

        model_config = OpenFold3.get_pretrained_config("openfold3")

    if args.precision == "32-true":
        model_config.set_dtype(torch_mod.float32)

        def _force_fp32_extras(cfg: Any) -> None:
            if hasattr(cfg, "s_path_dtype"):
                cfg.s_path_dtype = torch_mod.float32
            if hasattr(cfg, "trimul_high_precision"):
                cfg.trimul_high_precision = True

        model_config._recursive_set(_force_fp32_extras)
        tri_backend = auto_select_triangle_attention_backend(torch_mod.float32)
        pair_backend = auto_select_pairwise_attention_backend(torch_mod.float32)
        model_config.set_triangle_attention_backend(tri_backend)
        model_config.set_pairwise_attention_backend(pair_backend)
    else:
        tri_backend = str(getattr(model_config.trunk, "triangle_attention_backend", "UNKNOWN"))
        pair_backend = str(getattr(model_config.trunk, "pairwise_attention_backend", "UNKNOWN"))
        if tri_backend == "VANILLA":
            raise RuntimeError("BioIR bf16-mixed resolved triangle_attention_backend='VANILLA'")

    if args.cuda_graph == "off":
        model_config.disable_cuda_graphs()

    if args.model == "boltz2":
        if args.frame_reuse == "exact":
            model_config.structure_module.atom_diffusion.frame_reuse_period = 0
        frame_reuse_period = model_config.structure_module.atom_diffusion.frame_reuse_period
    else:
        if args.frame_reuse == "exact":
            model_config.edm_sampling_config.frame_reuse_period = 0
        frame_reuse_period = model_config.edm_sampling_config.frame_reuse_period

    return model_config, {
        "triangle_attention_backend": tri_backend,
        "pairwise_attention_backend": pair_backend,
        "frame_reuse_period": frame_reuse_period,
    }


def _collect_graph_stats(model: Any, graph_region_cls: Any) -> dict[str, int]:
    totals = {"warmup": 0, "capture": 0, "replay": 0, "eviction": 0, "fallback": 0, "out_of_range": 0}
    if graph_region_cls is None:
        return totals
    for mod in model.modules():
        if isinstance(mod, graph_region_cls) and getattr(mod, "tracker", None) is not None:
            counts = getattr(mod.tracker, "execution_counts", None)
            if counts:
                for key in totals:
                    totals[key] += int(counts.get(key, 0))
    return totals


def _verify_cif_finite(cif_path: Path, gemmi_mod: Any) -> None:
    st = gemmi_mod.read_structure(str(cif_path))
    coords = [a.pos for m in st for c in m for r in c for a in r]
    if not coords or not all(math.isfinite(v) for p in coords for v in (p.x, p.y, p.z)):
        raise ValueError(f"BioIR wrote non-finite or empty coordinates in {cif_path}")


def _build_input_request(spec: dict[str, Any]) -> Any:
    from bionemo_ir.data.schemas import InputRequest, MSARecord, Polymer

    polymers = [
        Polymer(
            polymer_type=p["polymer_type"],
            chain_id=list(p["chain_id"]),
            sequence=p["sequence"],
            msas=[MSARecord(**m) for m in p["msas"]],
            paired_msas=[MSARecord(**m) for m in p["paired_msas"]],
            templates=None,
        )
        for p in spec["polymers"]
    ]
    return InputRequest(input_id=spec["input_id"], polymers=polymers)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    source = source_for_model(args.model)
    bioir_repo = args.bioir_repo if args.bioir_repo is not None else DEFAULT_BIOIR_REPO
    spec: dict[str, Any] | None = None
    assets: dict[str, Any] = {}
    ckpt_path: Path | None = None
    weights_sha: str | None = None
    input_sha: str | None = None
    bioir_identity: dict[str, Any] = {
        "path": str(bioir_repo),
        "commit": None,
        "dirty": None,
        "pinned_match": False,
        "allow_unpinned": bool(args.allow_unpinned),
    }
    gpu_info: dict[str, Any] = {"available": False}
    allocator_label = "pytorch default" if args.allocator == "default" else "expandable_segments:True"
    counts: dict[str, int] = {}
    runtime_meta: dict[str, Any] = {}
    tokens: int | None = None
    padded_tokens: int | None = None
    atoms: int | None = None
    measurement: CudaMeasurement | None = None
    caveats: list[str] = []

    try:
        if has_output_conflict(args.out_dir):
            raise FileExistsError(f"Refusing pre-existing non-empty output path: {args.out_dir}")

        bioir_repo, bioir_identity = resolve_source_dir(
            args.bioir_repo,
            source["path"],
            DEFAULT_BIOIR_REPO,
            source["commit"],
            allow_unpinned=args.allow_unpinned,
            repo_root=REPO,
        )
        spec = load_input_spec(
            args.model,
            input_yaml=args.input_yaml,
            query_json=args.query_json,
            fold_input=args.fold_input,
        )
        input_sha = file_sha256(Path(spec["source_path"]))
        assets = _resolve_weights_and_metadata(args, must_exist=not args.dry_run)

        if args.dry_run:
            print(json.dumps(_dry_plan(args, source, bioir_identity, spec, assets), indent=2, sort_keys=True))
            return EXIT_OK

        ckpt_path = assets["ckpt_path"]
        weights_sha = file_sha256(ckpt_path)

        out_dir = refuse_existing_dir(args.out_dir)
        cache_root = out_dir / "cache"
        _configure_allocator_and_caches(args, cache_root)

        if args.model == "boltz2":
            os.environ["BOLTZ2_CKPT"] = str(ckpt_path)
            os.environ["BOLTZ_CCD_PATH"] = str(assets["ccd_path"])
            os.environ["BOLTZ_MOL_DIR"] = str(assets["mol_dir"])
        else:
            os.environ["OPENFOLD3_CKPT"] = str(ckpt_path)

        if str(bioir_repo) not in sys.path:
            sys.path.insert(0, str(bioir_repo))

        import biotite.structure.info as biotite_info  # noqa: E402
        import gemmi  # noqa: E402
        import numpy as np  # noqa: E402
        import torch  # noqa: E402

        if args.model == "openfold3":
            biotite_info.set_ccd_path(assets["ccd_path"])

        import bionemo_ir  # noqa: E402

        origin = getattr(bionemo_ir, "__file__", None)
        if (bioir_repo / "bionemo_ir").is_dir() and (
            origin is None or not Path(origin).resolve().is_relative_to(bioir_repo.resolve())
        ):
            raise RuntimeError(f"BioIR imported from {origin}, outside pinned checkout {bioir_repo}")

        from bionemo_ir.data.utils import get_all_atom_types, get_all_residue_types  # noqa: E402
        from bionemo_ir.data.writers import CIFWriter  # noqa: E402
        from bionemo_ir.pipeline.engine import FoldingEngine, _is_model_column  # noqa: E402
        from bionemo_ir.pipeline.processor.engine_proc import (  # noqa: E402
            EngineProcessorConfig,
            build_processor,
        )
        from bionemo_ir.pipeline.stages.configs import (  # noqa: E402
            FeatureGeneratorStageConfig,
            WriterStageConfig,
        )
        from bionemo_ir.pipeline.utils import SAMPLING_SEED_ARG, SAMPLING_SEED_COLUMN  # noqa: E402

        from tools.port_accuracy.rank import append_ranking_csv  # noqa: E402

        try:
            from bionemo_ir._torch.graph_optimization import GraphRegion
        except ImportError:
            GraphRegion = None

        gpu_info = gpu_identity_from_torch(torch)
        measurement = CudaMeasurement(
            warmup=bool(args.warmup),
            repeats=args.repeats,
            preserve_peak_across_internal_resets=True,
        )

        model_config, cfg_meta = _configure_model_config(args, torch)
        runtime_meta.update(
            {
                "bionemo_ir_version": getattr(bionemo_ir, "__version__", None),
                "bionemo_ir_origin": str(origin) if origin else None,
                "cuda_graph_policy": args.cuda_graph,
                "frame_reuse_policy": args.frame_reuse,
                "compact_confidence": bool(args.compact_confidence),
                "ccd_path": str(assets["ccd_path"]),
                **cfg_meta,
            }
        )
        if cfg_meta["frame_reuse_period"] not in (0, None):
            caveats.append(f"frame_reuse_period={cfg_meta['frame_reuse_period']!r} active")

        raw_out = out_dir / "raw"
        bioir_source = MODEL_SOURCES[args.model]
        res_type_map = dict(enumerate(get_all_residue_types(bioir_source)))
        atom_type_map = dict(enumerate(get_all_atom_types(bioir_source)))

        proc_cfg = EngineProcessorConfig(
            model_source=bioir_source,
            executor_backend=None,
            should_continue_on_error=False,
            engine_kwargs={"config": model_config, "profile_inference": False},
            feature_generator_stage=FeatureGeneratorStageConfig(init_context={"random_seed": args.seed}),
            writer_stage=WriterStageConfig(output_path=str(raw_out), format="cif"),
            metadata=assets["metadata"],
            runtime_args={
                "recycling_steps": args.recycles,
                "num_sampling_steps": args.steps,
                "diffusion_samples": args.samples,
                "sampling_seed": args.seed,
            },
            compact_confidence=bool(args.compact_confidence),
        )

        cueq_mod = importlib.import_module("bionemo_ir._torch.attention_backend.triangle_attention.cuequiv")
        heur_mod = importlib.import_module("bionemo_ir._torch.attention_backend.triangle_attention.heuristic")
        klib_mod = importlib.import_module("bionemo_ir._torch.utils.kernel._cutedsl_kernel_library")

        def bump(key: str) -> None:
            counts[key] = counts.get(key, 0) + 1

        orig_cueq_invoke = cueq_mod._invoke_triangle_attention_kernel
        orig_heur_forward = heur_mod.HeuristicTriangleAttention.forward
        orig_klib_pop = klib_mod.populate_compiled_cache_from_library

        def counted_cueq(*c_args: Any, **c_kwargs: Any) -> Any:
            try:
                out = orig_cueq_invoke(*c_args, **c_kwargs)
            except BaseException:
                bump("cueq.triangle_attention.fallback")
                raise
            bump("cueq.triangle_attention")
            return out

        def counted_heur(self_h: Any, *h_args: Any, **h_kwargs: Any) -> Any:
            out = orig_heur_forward(self_h, *h_args, **h_kwargs)
            bump("bioir.heuristic_triangle_attention")
            last_name = getattr(self_h, "last_backend_name", None)
            if last_name == "SDPA":
                bump("cueq.triangle_attention.fallback")
            elif last_name:
                bump(f"bioir.heuristic.{last_name}")
            return out

        def counted_klib(cache: Any, key: Any, family: str, factory: Any) -> Any:
            already = key in cache
            out = orig_klib_pop(cache, key, family, factory)
            if not already:
                bump("bioir.cutedsl_cubin_loads")
                bump(f"bioir.cutedsl.{family}.loads")
            return out

        state: dict[str, Any] = {
            "pass_graph_deltas": [],
            "heur_routes": [],
            "structures": [],
            "ranking_csv": None,
            "samples_written": 0,
            "executed": False,
        }
        coord_key = "coords" if args.model == "boltz2" else "atom_positions_predicted"

        def instrumented_execute(self_eng: Any, batch: dict[str, Any]) -> Any:
            nonlocal tokens, padded_tokens, atoms
            if state["executed"]:
                raise RuntimeError("BioIR baseline adapter expects a single input per subprocess")
            state["executed"] = True

            sampling_seed = batch.get(SAMPLING_SEED_COLUMN)
            model_batch = {key: value for key, value in batch.items() if _is_model_column(key)}
            device_batch = self_eng.transfer_batch_to_device(model_batch)
            run_args = dict(self_eng.runtime_args)
            if sampling_seed is not None and run_args.get(SAMPLING_SEED_ARG) is None:
                run_args[SAMPLING_SEED_ARG] = int(sampling_seed)

            if args.model == "boltz2":
                tokens = int(device_batch["token_pad_mask"][0].bool().sum().item())
                padded_tokens = int(device_batch["res_type"].shape[1])
                atoms = int(device_batch["atom_pad_mask"][0].bool().sum().item())
            else:
                tokens = int(device_batch["token_mask"][0].bool().sum().item())
                enable_pad = bool(getattr(self_eng.model_config, "enable_token_pad", True))
                padded_tokens = ((tokens + 7) // 8) * 8 if enable_pad else tokens
                atoms = int(device_batch["atom_mask"][0].bool().sum().item())

            saved_devices: dict[tuple[Any, ...], Any] = {}
            saved_tensors: dict[str, Any] | None = None
            saved_non_tensors: dict[str, Any] | None = None
            original_keys = list(device_batch.keys())
            rng_py: Any = None
            rng_np: Any = None
            rng_cpu: Any = None
            rng_cuda: Any = None
            if args.warmup:
                tensor_only = {k: v for k, v in device_batch.items() if torch.is_tensor(v)}
                saved_non_tensors = {
                    k: copy.copy(v) for k, v in device_batch.items() if not torch.is_tensor(v)
                }
                saved_tensors = snapshot_tensors(tensor_only, saved_devices, torch)
                rng_py = random.getstate()
                rng_np = np.random.get_state()
                rng_cpu = torch.get_rng_state()
                rng_cuda = torch.cuda.get_rng_state_all()

            pass_idx = 0
            prev_graph = _collect_graph_stats(self_eng.model, GraphRegion)

            def prepare_call() -> None:
                if pass_idx > 0 and args.warmup and saved_tensors is not None and saved_non_tensors is not None:
                    for key in list(device_batch.keys()):
                        if key not in original_keys:
                            del device_batch[key]
                    restored = restore_tensors(saved_tensors, saved_devices, torch)
                    for key in original_keys:
                        if key in restored:
                            device_batch[key] = restored[key]
                        else:
                            device_batch[key] = copy.copy(saved_non_tensors[key])
                    random.setstate(rng_py)
                    np.random.set_state(rng_np)
                    torch.set_rng_state(rng_cpu)
                    torch.cuda.set_rng_state_all(rng_cuda)

            def forward_call() -> Any:
                nonlocal pass_idx, prev_graph
                before_cueq = counts.get("cueq.triangle_attention", 0)
                before_heur = counts.get("bioir.heuristic_triangle_attention", 0)
                before_klib = counts.get("bioir.cutedsl_cubin_loads", 0)
                with torch.inference_mode():
                    raw_out = self_eng.model(device_batch, **run_args)
                cur_graph = _collect_graph_stats(self_eng.model, GraphRegion)
                delta = {k: cur_graph[k] - prev_graph[k] for k in cur_graph}
                state["pass_graph_deltas"].append({"pass": pass_idx, **delta})
                prev_graph = cur_graph

                if args.precision == "bf16-mixed":
                    if counts.get("cueq.triangle_attention.fallback", 0) > 0:
                        raise RuntimeError("BioIR bf16-mixed triggered triangle-attention SDPA/fallback")
                    accel_seen = (
                        (counts.get("cueq.triangle_attention", 0) - before_cueq)
                        + (counts.get("bioir.heuristic_triangle_attention", 0) - before_heur)
                        + (counts.get("bioir.cutedsl_cubin_loads", 0) - before_klib)
                    ) > 0
                    if (pass_idx == 0 or delta["replay"] == 0) and not accel_seen:
                        raise RuntimeError("BioIR bf16-mixed executed without accelerated kernel dispatch")
                pass_idx += 1
                return raw_out

            raw_output = measurement.run(
                forward_call,
                lambda out: out[coord_key],
                prepare=prepare_call,
            )

            for mod in self_eng.model.modules():
                if isinstance(mod, heur_mod.HeuristicTriangleAttention):
                    for route in getattr(mod, "route_provenance", ()):
                        if route.get("backend") == "SDPA":
                            raise RuntimeError(f"BioIR HeuristicTriangleAttention routed to SDPA: {route}")
                        if len(state["heur_routes"]) < 16:
                            state["heur_routes"].append(route)

            coords_tensor = raw_output[coord_key]
            n_samples = int(coords_tensor.shape[1])
            struct_root = out_dir / "structures" / spec["input_id"]
            scores: list[float] = []
            written_paths: list[str] = []

            for sample_idx in range(n_samples):
                sliced_raw = slice_sample_output(args.model, raw_output, sample_idx, n_samples)
                sample_folding = self_eng.postprocessor(device_batch, sliced_raw)
                sample_folding["pae"] = None
                sample_folding["pde"] = None
                sample_dir = struct_root / f"seed-{args.seed}_sample-{sample_idx}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                cif_path = sample_dir / f"{spec['input_id']}_seed-{args.seed}_sample-{sample_idx}_model.cif"
                CIFWriter(
                    res_type_mapping=res_type_map,
                    atom_type_mapping=atom_type_map,
                    output_path=str(cif_path),
                ).write(sample_folding)
                _verify_cif_finite(cif_path, gemmi)
                written_paths.append(str(cif_path))
                scores.append(extract_sample_ranking_score(args.model, raw_output, sample_idx))

            ranking_csv = struct_root / f"{spec['input_id']}_ranking_scores.csv"
            append_ranking_csv(ranking_csv, args.seed, scores)
            state["structures"] = written_paths
            state["ranking_csv"] = str(ranking_csv)
            state["samples_written"] = n_samples

            top_folding = self_eng.postprocessor(device_batch, raw_output)
            top_folding["pae"] = None
            top_folding["pde"] = None
            return top_folding

        with ExitStack() as stack:
            if args.model == "boltz2":
                b_conf = importlib.import_module("bionemo_ir._torch.modules.boltz.confidence")
                orig_print = getattr(b_conf, "print", print)

                def _raise_compute_ptms(*p_args: Any, **p_kwargs: Any) -> Any:
                    msg = " ".join(str(a) for a in p_args)
                    if "Error in compute_ptms" in msg:
                        raise RuntimeError(f"BioIR Boltz2 confidence module failed: {msg}")
                    return orig_print(*p_args, **p_kwargs)

                stack.enter_context(patch.object(b_conf, "print", _raise_compute_ptms, create=True))

            stack.enter_context(patch.object(cueq_mod, "_invoke_triangle_attention_kernel", counted_cueq))
            stack.enter_context(patch.object(heur_mod.HeuristicTriangleAttention, "forward", counted_heur))
            stack.enter_context(patch.object(klib_mod, "populate_compiled_cache_from_library", counted_klib))
            stack.enter_context(patch.object(FoldingEngine, "execute", instrumented_execute))

            processor = build_processor(proc_cfg)
            request = _build_input_request(spec)
            outputs = processor([{"record": request, "__record_id": spec["input_id"]}])

        failed = [row for row in outputs if (row.get("__inference_error__") or {}).get("error_msg")]
        if failed:
            err = (failed[0].get("__inference_error__") or {}).get("error_msg")
            raise RuntimeError(f"BioIR processor failed: {err}")
        if not state["executed"] or state["ranking_csv"] is None:
            raise RuntimeError("BioIR FoldingEngine.execute did not complete structure generation")

        msum = measurement.summary()
        runtime_meta.update(
            {
                "kernel_counts": counts,
                "graph_deltas_per_pass": state["pass_graph_deltas"],
                "heuristic_routes_sample": state["heur_routes"],
                "samples_written": state["samples_written"],
                "forwards": msum["forwards"],
            }
        )
        mem = unified_memory_block(
            peak_allocated_gib=msum["peak_allocated_gib"],
            peak_reserved_gib=msum["peak_reserved_gib"],
            cold_allocated_gib=msum["cold_allocated_gib"],
            warm_allocated_gib=msum["warm_allocated_gib"],
        )
        record = unified_record(
            program=source["program"],
            model=source["model"],
            target=args.target,
            seed=args.seed,
            status="fit",
            failure_class=None,
            first_error_line=None,
            precision=args.precision,
            allocator=allocator_label,
            memory_counter="PyTorch max_memory_allocated / max_memory_reserved",
            memory_region="FoldingEngine.execute isolated forward",
            gpu=gpu_info,
            workload={
                "recycles": args.recycles,
                "trunk_passes": args.recycles + 1,
                "samples": args.samples,
                "steps": args.steps,
                "warmup": bool(args.warmup),
                "repeats": args.repeats,
            },
            tokens=tokens,
            padded_tokens=padded_tokens,
            atoms=atoms,
            input_sha256=input_sha,
            weights_path=str(ckpt_path),
            weights_sha256=weights_sha,
            repo_root=str(REPO),
            official_repo=bioir_identity,
            timing_s=msum["timing"],
            memory_gib=mem,
            coords_finite=True,
            structures=state["structures"],
            ranking_csv=state["ranking_csv"],
            runtime=runtime_meta,
            caveats=caveats,
        )
        write_json_atomic(out_dir / "record.json", record)
        write_json_atomic(out_dir / "status.json", unified_status(record))
        print(json.dumps(unified_status(record), indent=2, sort_keys=True))
        return EXIT_OK
    except BaseException as exc:
        root_exc = _unwrap_exception(exc)
        if measurement is not None and measurement.error is not None:
            failure_class, err_line, exit_code = measurement.error
        else:
            failure_class, err_line, exit_code = classify_exception(root_exc)
        status_name = "oom" if failure_class == "oom" else ("nonfinite" if exit_code == EXIT_NONFINITE else "error")
        msum = (
            measurement.summary()
            if measurement is not None
            else {
                "timing": timing_summary([], warmup=bool(args.warmup)),
                "peak_allocated_gib": None,
                "peak_reserved_gib": None,
                "cold_allocated_gib": None,
                "warm_allocated_gib": None,
                "forwards": [],
            }
        )
        runtime_meta.update({"kernel_counts": counts, "forwards": msum["forwards"]})
        mem = unified_memory_block(
            peak_allocated_gib=msum["peak_allocated_gib"],
            peak_reserved_gib=msum["peak_reserved_gib"],
            cold_allocated_gib=msum["cold_allocated_gib"],
            warm_allocated_gib=msum["warm_allocated_gib"],
        )
        record = unified_record(
            program=source["program"],
            model=source["model"],
            target=args.target,
            seed=args.seed,
            status=status_name,
            failure_class=failure_class,
            first_error_line=first_line_of(err_line),
            precision=args.precision,
            allocator=allocator_label,
            memory_counter="PyTorch max_memory_allocated / max_memory_reserved",
            memory_region="FoldingEngine.execute isolated forward",
            gpu=gpu_info,
            workload={
                "recycles": args.recycles,
                "trunk_passes": args.recycles + 1,
                "samples": args.samples,
                "steps": args.steps,
                "warmup": bool(args.warmup),
                "repeats": args.repeats,
            },
            tokens=tokens,
            padded_tokens=padded_tokens,
            atoms=atoms,
            input_sha256=input_sha,
            weights_path=str(ckpt_path) if ckpt_path is not None else None,
            weights_sha256=weights_sha,
            repo_root=str(REPO),
            official_repo=bioir_identity,
            timing_s=msum["timing"],
            memory_gib=mem,
            coords_finite=False if exit_code == EXIT_NONFINITE else None,
            structures=[],
            ranking_csv=None,
            runtime=runtime_meta,
            caveats=caveats,
        )
        if not has_output_conflict(args.out_dir):
            refuse_existing_dir(args.out_dir)
        if args.out_dir.is_dir():
            try:
                write_json_atomic(args.out_dir / "record.json", record)
                write_json_atomic(args.out_dir / "status.json", unified_status(record))
            except OSError:
                pass
        print(json.dumps(unified_status(record), indent=2, sort_keys=True), file=sys.stderr)
        return exit_code if exit_code != EXIT_OK else EXIT_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
