#!/usr/bin/env python3
"""Reproducible multi-length memory, timing, and E2E accuracy benchmark for ResFold.

Runs each ``(model, arm, case, seed)`` cell inside its own isolated subprocess over an explicit or discovered list of
prepared complexes (with optional ``--stop-after-oom``), records per-phase memory peaks and timing, writes heavy-atom
mmCIF structures + ranking CSVs for fitted runs, and scores end-to-end structural accuracy (TM-score, CA lDDT, and
optional local covalent geometry) against experimental reference structures.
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
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from benchmarks.run import score_cells, timeline_trace  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.af3.model import resfold_fold as af3_resfold_fold  # noqa: E402
from src.models.af3.virtualfold import virtualfold_fold as af3_virtualfold_fold  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.offload_rules import RULES as BOLTZ2_RULES  # noqa: E402
from src.models.boltz2.virtualfold import virtualfold_fold as boltz2_virtualfold_fold  # noqa: E402
from src.models.openfold3 import model as openfold3_model  # noqa: E402
from src.models.openfold3.config import DEFAULT_RELEASE as OF3_DEFAULT_RELEASE  # noqa: E402
from src.models.openfold3.config import RELEASES as OF3_RELEASES  # noqa: E402
from src.models.openfold3.offload_rules import RULES as OF3_RULES  # noqa: E402
from src.models.openfold3.trunk import Draws as OF3Draws  # noqa: E402
from src.runtime import offload_events  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.packed_logits import (  # noqa: E402
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
)
from src.runtime.policy import FastPolicy  # noqa: E402
from src.runtime.resfold import ResFoldConfig  # noqa: E402
from src.runtime.virtualfold import VirtualFoldConfig  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

SCHEMA_VERSION = 1
GIB = float(2**30)
DEFAULT_USALIGN = "/mnt/fuse4_data/tae/tools/USalign/USalign"
DEFAULT_PREPARED_DIR = Path("/home/tae/protein-sequence-input-data")
DEFAULT_ARMS = ("control_bf16", "resfold_mxfp8_u2_pruned", "resfold_mxfp8_head_mixed")
DEFAULT_TOKENS = "2048,4096,8192,12288,16384,20480,24576,28672,32768"

WORKLOAD_DEFAULTS: dict[str, dict[str, int]] = {
    "af3": {"recycles": 10, "steps": 200, "samples": 5},
    "boltz2": {"recycles": 3, "steps": 200, "samples": 5},
    "openfold3": {"recycles": 3, "steps": 200, "samples": 5},
}

AA1_TO_AA3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    "U": "SEC", "O": "PYL", "X": "UNK",
}
STD_AA3_LIST = (
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
)
RNA1_TO_COMP = {"A": "A", "G": "G", "C": "C", "U": "U", "N": "N"}
DNA1_TO_COMP = {"A": "DA", "G": "DG", "C": "DC", "T": "DT", "N": "DN"}
STD_POLYMER_COMPS = frozenset((*STD_AA3_LIST, "A", "G", "C", "U", "N", "DA", "DG", "DC", "DT", "DN"))
# AF3 token order: 0..19 AA, 20=protein UNK, 21=gap/other UNK, 22..25 RNA (A,G,C,U), 26..29 DNA (DA,DG,DC,DT)
# (src/models/af3/templates.py:60-68).
AF3_AATYPE_TO_COMP = {i: aa for i, aa in enumerate(STD_AA3_LIST)} | {
    22: "A", 23: "G", 24: "C", 25: "U", 26: "DA", 27: "DG", 28: "DC", 29: "DT",
}
# OpenFold3 token order: 0..19 AA, 21..25 RNA (A,G,C,U,N), 26..30 DNA (DA,DG,DC,DT,DN)
# (src/models/openfold3/heads.py:42-43).
OF3_RESTYPE_TO_COMP = {i: aa for i, aa in enumerate(STD_AA3_LIST)} | {
    21: "A", 22: "G", 23: "C", 24: "U", 25: "N", 26: "DA", 27: "DG", 28: "DC", 29: "DT", 30: "DN",
}
ATOMIC_SYMBOLS = {
    1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 11: "NA", 12: "MG", 15: "P",
    16: "S", 17: "CL", 19: "K", 20: "CA", 25: "MN", 26: "FE", 29: "CU",
    30: "ZN", 34: "SE", 35: "BR", 53: "I",
}
FALLBACK_BACKBONE_ATOMS = ("N", "CA", "C", "O", "CB", "CG", "CD", "CE", "CZ", "NZ")
CIF_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9'_+*,-]*$")

CSV_COLUMNS = (
    "model",
    "arm",
    "backend",
    "case",
    "pdb_id",
    "tokens",
    "seed",
    "status",
    "failure_class",
    "first_error_line",
    "gpu_name",
    "allocator",
    "memory_counter",
    "recycles",
    "steps",
    "samples",
    "warmup",
    "repeats",
    "cold_s",
    "warm_median_s",
    "warm_spread_pct",
    "trunk_s",
    "diffusion_s",
    "heads_s",
    "peak_allocated_gib",
    "peak_reserved_gib",
    "trunk_peak_allocated_gib",
    "diffusion_peak_allocated_gib",
    "heads_peak_allocated_gib",
    "host_peak_rss_gib",
    "tm_score",
    "rmsd",
    "lddt",
    "lddt_matched_residues",
    "lddt_reference_residues",
    "geometry_status",
    "clashes_top",
    "bond_outliers_top",
    "angle_outliers_top",
    "speedup_vs_control",
    "trunk_speedup_vs_control",
    "diffusion_speedup_vs_control",
    "tm_delta_vs_control",
    "lddt_delta_vs_control",
    "coord_rmsd_vs_control",
    "coord_max_abs_vs_control",
    "comm_h2d_gib",
    "comm_d2h_gib",
    "comm_total_gib",
    "comm_h2d_gib_per_s",
    "comm_d2h_gib_per_s",
    "comm_copy_s",
    "comm_stall_s",
    "comm_exposed_wait_s",
    "comm_wait_pct",
    "comm_overlap_pct",
    "comm_quant_s",
    "comm_cpu_pack_s",
    "trunk_comm_h2d_gib",
    "trunk_comm_wait_s",
    "diffusion_comm_h2d_gib",
    "diffusion_comm_wait_s",
    "diffusion_active_tile_frac",
    "comm_traffic_reduction_vs_control",
    "record_path",
)


@dataclass(frozen=True)
class CaseSpec:
    name: str
    pdb_id: str | None
    tokens: int
    case_dir: Path | None
    fold_input: Path | None
    reference_cif: Path | None
    af3_batch: Path | None
    boltz2_batch: Path | None
    openfold3_batch: Path | None

    def batch_for(self, model: str) -> Path | None:
        if model == "af3":
            return self.af3_batch
        if model == "boltz2":
            return self.boltz2_batch
        return self.openfold3_batch


# ------------------------------------------------------------------ Helpers


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _first_line(text: str) -> str:
    for line in str(text).splitlines():
        clean = line.strip()
        if clean:
            return clean[:300]
    return ""


def _host_peak_rss_gib() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return round(float(raw) / GIB, 6)
    return round(float(raw) * 1024.0 / GIB, 6)


def _normalize_phase_name(name: str) -> str:
    return "heads" if name == "confidence" else name


def classify_failure(
    exc_or_text: BaseException | str,
    *,
    timed_out: bool = False,
    returncode: int | None = None,
) -> tuple[str, str]:
    """Classify subprocess or in-process failures without confusing host RAM or timeouts with GPU OOM."""
    if timed_out:
        msg = _first_line(str(exc_or_text)) or "subprocess timed out"
        return "timeout", msg
    if isinstance(exc_or_text, BaseException):
        text = f"{type(exc_or_text).__name__}: {exc_or_text}"
    else:
        text = str(exc_or_text)
    line = _first_line(text) or "unknown error"
    lower = text.lower()
    # Check host memory / pinned allocation failures BEFORE GPU OOM ("cudaHostAlloc ... out of memory").
    if any(
        tok in lower
        for tok in (
            "cudahostalloc",
            "host memory",
            "pin_memory",
            "hostgrid",
            "hostslabs",
            "cannot allocate memory",
            "page-locked",
        )
    ):
        return "host_oom", line
    if any(
        tok in lower
        for tok in (
            "outofmemoryerror",
            "cuda out of memory",
            "cuda error: out of memory",
            "cublas_status_alloc_failed",
            "resource_exhausted",
            "out of memory",
        )
    ):
        return "oom", line
    if any(tok in lower for tok in ("nonfinite", "non-finite", "nan coordinate", "inf coordinate")):
        return "nonfinite", line
    if isinstance(exc_or_text, (FileNotFoundError, ImportError, ModuleNotFoundError)) or any(
        tok in lower for tok in ("sm90", "cuda is unavailable", "filenotfounderror", "modulenotfounderror")
    ):
        return "setup", line
    if returncode in (-9, 137):
        return "host_oom", line if line != "unknown error" else f"killed by SIGKILL (rc={returncode})"
    return "error", line


def parse_csv_tokens(text: str | None) -> list[int]:
    if text is None:
        return []
    return e2e_driver.parse_tokens(text)


def parse_csv_nonneg_ints(text: str | None, *, flag_name: str) -> list[int]:
    if not text:
        raise ValueError(f"{flag_name} must name at least one non-negative integer")
    vals: list[int] = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            n = int(tok)
        except ValueError as exc:
            raise ValueError(f"invalid integer {tok!r} in {flag_name}") from exc
        if n < 0:
            raise ValueError(f"{flag_name} entries must be non-negative, got {n}")
        vals.append(n)
    if not vals:
        raise ValueError(f"{flag_name} must name at least one non-negative integer")
    return vals


def parse_csv_strings(text: str | None, *, flag_name: str) -> list[str]:
    if not text:
        return []
    items = [part.strip() for part in text.split(",") if part.strip()]
    if not items:
        raise ValueError(f"{flag_name} must name at least one item")
    return items


def parse_cases_file(path: Path) -> list[str]:
    """Read case names from a text file (one per line or comma/whitespace-separated; ``#`` comments ignored)."""
    if not path.is_file():
        raise FileNotFoundError(f"--cases-file not found: {path}")
    items: list[str] = []
    seen: set[str] = set()
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        for tok in re.split(r"[\s,]+", line):
            name = tok.strip()
            if name and name not in seen:
                seen.add(name)
                items.append(name)
    if not items:
        raise ValueError(f"--cases-file contains no case names: {path}")
    return items


# ------------------------------------------------------------------ Case Discovery


def _find_single(folder: Path, patterns: Sequence[str]) -> Path | None:
    for pat in patterns:
        matches = sorted(folder.glob(pat))
        if matches:
            return matches[0]
    return None


def _case_from_dir(case_dir: Path, entry_hint: Mapping[str, Any] | None = None) -> CaseSpec | None:
    meta_path = case_dir / "source_meta.json"
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tokens = None
    if entry_hint and entry_hint.get("tokens") is not None:
        tokens = int(entry_hint["tokens"])
    elif meta.get("total_tokens") is not None:
        tokens = int(meta["total_tokens"])
    else:
        m = re.match(r"^n(\d+)$", case_dir.name)
        if m:
            tokens = int(m.group(1))
    if tokens is None or tokens <= 0:
        return None

    pdb_id = None
    if entry_hint and entry_hint.get("pdb_id"):
        pdb_id = str(entry_hint["pdb_id"]).upper()
    elif meta.get("pdb_id"):
        pdb_id = str(meta["pdb_id"]).upper()

    fold_input: Path | None = None
    if entry_hint and entry_hint.get("fold_input"):
        cand = Path(entry_hint["fold_input"])
        fold_input = cand if cand.is_absolute() else (case_dir / cand)
        if not fold_input.is_file():
            fold_input = None
    if fold_input is None:
        fold_input = _find_single(
            case_dir,
            (
                "fold_input.json",
                f"{pdb_id.lower()}.json" if pdb_id else "*.none",
                "raw/*_with_msa.json",
                "raw/*.json",
            ),
        )
        if fold_input is None:
            for jpath in sorted(case_dir.glob("*.json")):
                if jpath.name not in ("source_meta.json", "manifest.json", "af3_batch.json"):
                    fold_input = jpath
                    break

    ref_cif: Path | None = None
    if meta.get("cif_file"):
        cand = case_dir / str(meta["cif_file"])
        if cand.is_file():
            ref_cif = cand
    if ref_cif is None:
        ref_cif = _find_single(case_dir, ("*-assembly1.cif", "*.cif", "raw/*.cif"))

    af3_batch = _find_single(case_dir, ("af3_batch.pkl.zst", "af3/*.pkl.zst", "*_batch.pkl.zst"))
    b2_batch = _find_single(case_dir, ("boltz2/batch.npz", "boltz2/*.npz"))
    of3_batch = _find_single(case_dir, ("openfold3/batch.npz", "openfold3/*.npz"))
    return CaseSpec(
        name=case_dir.name,
        pdb_id=pdb_id,
        tokens=tokens,
        case_dir=case_dir,
        fold_input=fold_input,
        reference_cif=ref_cif,
        af3_batch=af3_batch,
        boltz2_batch=b2_batch,
        openfold3_batch=of3_batch,
    )


def discover_cases(
    *,
    prepared_dir: Path | None,
    cases_filter: Sequence[str] = (),
    synthetic: bool = False,
    tokens: Sequence[int] = (),
) -> list[CaseSpec]:
    """Discover real prepared cases or construct ascending synthetic cases."""
    if synthetic:
        unique_tokens = sorted(set(int(t) for t in tokens))
        if not unique_tokens:
            raise ValueError("--synthetic requires positive token lengths in --tokens")
        return [
            CaseSpec(
                name=f"n{n}",
                pdb_id=None,
                tokens=n,
                case_dir=None,
                fold_input=None,
                reference_cif=None,
                af3_batch=None,
                boltz2_batch=None,
                openfold3_batch=None,
            )
            for n in unique_tokens
        ]

    if prepared_dir is None:
        raise ValueError("--prepared-dir is required unless --synthetic is set")
    root = Path(prepared_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"prepared directory does not exist: {root}")

    found_by_name: dict[str, CaseSpec] = {}
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        for entry in doc.get("cases") or []:
            rel_dir = entry.get("dir")
            if not rel_dir:
                continue
            cdir = root / str(rel_dir)
            if not cdir.is_dir():
                continue
            spec = _case_from_dir(cdir, entry_hint=entry)
            if spec is not None:
                found_by_name[spec.name] = spec

    if cases_filter:
        for name in cases_filter:
            if name not in found_by_name:
                cdir = root / name
                if cdir.is_dir():
                    spec = _case_from_dir(cdir)
                    if spec is not None:
                        found_by_name[spec.name] = spec
            if name not in found_by_name:
                raise FileNotFoundError(f"requested case {name!r} not found under {root}")
        cases = [found_by_name[name] for name in cases_filter]
    else:
        for child in sorted(root.iterdir()):
            if child.is_dir() and child.name not in found_by_name and child.name not in ("logs", "colabfold_cache"):
                spec = _case_from_dir(child)
                if spec is not None:
                    found_by_name[spec.name] = spec
        cases = list(found_by_name.values())

    if not cases:
        raise FileNotFoundError(f"no valid prepared cases found under {root}")
    return sorted(cases, key=lambda c: (c.tokens, c.name))


# ------------------------------------------------------------------ Multi-Length Case Sweep


def run_case_sweep(
    cases: Sequence[CaseSpec],
    probe_fn: Callable[[int], str],
    *,
    stop_after_oom: bool = False,
    on_skip: Callable[[int, str], None] | None = None,
) -> dict[str, Any]:
    """Run ascending cases in order, optionally skipping larger lengths after the first GPU OOM."""
    if not cases:
        raise ValueError("case ladder must be non-empty")

    lo_idx: int | None = None
    hi_idx: int | None = None
    unresolved: str | None = None
    oom_case: str | None = None
    ran_cases: list[str] = []
    statuses: list[str] = []

    for idx, case in enumerate(cases):
        if oom_case is not None:
            if on_skip is not None:
                on_skip(idx, oom_case)
            continue
        status = probe_fn(idx)
        statuses.append(status)
        ran_cases.append(case.name)
        if status == "oom" and stop_after_oom:
            oom_case = case.name
        elif status not in ("fit", "oom") and unresolved is None:
            unresolved = status

    lo_idx = max((i for i, s in enumerate(statuses) if s == "fit"), default=None)
    hi_idx = min(
        (i for i, s in enumerate(statuses) if s == "oom" and (lo_idx is None or i > lo_idx)),
        default=None,
    )

    if unresolved is not None:
        b_stat = "unresolved"
    elif lo_idx is None and hi_idx is not None:
        b_stat = "below_min"
    elif hi_idx is not None:
        b_stat = "bounded"
    else:
        b_stat = "open_upper"

    return {
        "bracket_status": b_stat,
        "unresolved_reason": unresolved,
        "largest_fit_index": lo_idx,
        "largest_fit_case": None if lo_idx is None else cases[lo_idx].name,
        "largest_fit_tokens": None if lo_idx is None else cases[lo_idx].tokens,
        "smallest_gpu_oom_index": hi_idx,
        "smallest_gpu_oom_case": None if hi_idx is None else cases[hi_idx].name,
        "smallest_gpu_oom_tokens": None if hi_idx is None else cases[hi_idx].tokens,
        "ran_cases": ran_cases,
    }


# ------------------------------------------------------------------ Direct Heavy-Atom mmCIF Writer


def _quote_cif(val: str) -> str:
    if not val:
        return "."
    if any(ch.isspace() for ch in val) or val[0] in "_#" or ("'" in val and '"' in val):
        if "'" not in val:
            return f"'{val}'"
        if '"' not in val:
            return f'"{val}"'
    if "'" in val:
        return f'"{val}"'
    if '"' in val:
        return f"'{val}'"
    return val


def _expand_fold_input_tokens(fold_input_path: Path | None) -> list[tuple[str, str, str, str]] | None:
    """Return per-token ``(asym_id, entity_id, seq_id, comp_id_3)`` from AF3 v4 ``fold_input.json``."""
    if fold_input_path is None or not fold_input_path.is_file():
        return None
    doc = json.loads(fold_input_path.read_text(encoding="utf-8"))
    polymer_maps = {
        "protein": AA1_TO_AA3,
        "rna": RNA1_TO_COMP,
        "dna": DNA1_TO_COMP,
    }
    rows: list[tuple[str, str, str, str]] = []
    for ent_idx, entry in enumerate(doc.get("sequences") or [], start=1):
        kind = next((k for k in polymer_maps if k in entry), None)
        if kind is None:
            return None  # non-polymer entries (e.g. ligand) atomize across tokens; fall back to batch tensors
        polymer = entry[kind]
        ids = polymer["id"] if isinstance(polymer["id"], list) else [polymer["id"]]
        seq = str(polymer["sequence"])
        comp_map = polymer_maps[kind]
        ent_str = str(ent_idx)
        for cid in ids:
            for pos, base1 in enumerate(seq, start=1):
                rows.append((str(cid), ent_str, str(pos), comp_map.get(base1.upper(), "UNK")))
    return rows or None


def _decode_atom_names(chars: np.ndarray) -> list[str]:
    """Decode ``[M, 4]`` AF3/Boltz-2/OF3 ``ord(c) - 32`` codes to atom name strings."""
    names: list[str] = []
    for row in chars:
        chars_decoded = []
        ok = True
        for code in row:
            c = int(code)
            if c <= 0 or c == 0:
                continue
            ch = chr(c + 32)
            if ch.isspace():
                continue
            if not (33 <= ord(ch) <= 126):
                ok = False
                break
            chars_decoded.append(ch)
        name = "".join(chars_decoded) if ok else ""
        names.append(name)
    return names


def _extract_model_structure_payload(
    model_name: str,
    batch: Mapping[str, torch.Tensor],
    out: Mapping[str, Any],
) -> dict[str, Any]:
    """Normalize coordinates, per-atom pLDDT (0..100), ranking scores, atom metadata, and element symbols."""
    if model_name == "af3":
        mask = batch["pred_dense_atom_mask"].detach().cpu().numpy().astype(bool)  # [N, 24]
        n_tok, slots = mask.shape
        xyz_all = out["diffusion_samples"]["atom_positions"].detach().cpu().float().numpy()[:, mask]  # [S, A, 3]
        plddt_t = out.get("predicted_lddt")
        if plddt_t is not None:
            plddt_all = plddt_t.detach().cpu().float().numpy()[:, mask]
        else:
            plddt_all = np.full(xyz_all.shape[:2], 50.0, dtype=np.float32)
        ranks_t = out.get("ranking_confidence")
        if ranks_t is not None:
            ranks = ranks_t.detach().cpu().float().numpy().reshape(-1)
            ranking_metric = "ranking_confidence"
        else:
            ranks = plddt_all.mean(axis=1) / 100.0
            ranking_metric = "mean_plddt_proxy"
        tok_idx = np.broadcast_to(np.arange(n_tok)[:, None], (n_tok, slots))[mask]
        atom_names = _decode_atom_names(batch["ref_atom_name_chars"].detach().cpu().numpy()[mask])
        elem_z = batch["ref_element"].detach().cpu().numpy()[mask].astype(np.int64)
        asym_tok = batch["asym_id"].detach().cpu().numpy().astype(np.int64)
        ent_tok = batch["entity_id"].detach().cpu().numpy().astype(np.int64)
        res_tok = batch["residue_index"].detach().cpu().numpy().astype(np.int64)
        aa_tok = batch["aatype"].detach().cpu().numpy().astype(np.int64)
        comp_tok = [AF3_AATYPE_TO_COMP.get(int(i), "UNK") for i in aa_tok]
        valid_tok_mask = (
            batch["seq_mask"].detach().cpu().numpy().astype(bool).reshape(-1)
            if "seq_mask" in batch
            else np.ones(n_tok, dtype=bool)
        )
    elif model_name == "boltz2":
        mask = batch["atom_pad_mask"][0].detach().cpu().numpy().astype(bool)  # [A]
        xyz_all = out["sample_atom_coords"].detach().cpu().float().numpy()[:, mask]
        if "atom_to_token_idx" in batch:
            tok_full = batch["atom_to_token_idx"][0].detach().cpu().numpy().astype(np.int64)
        else:
            tok_full = batch["atom_to_token"][0].detach().cpu().numpy().argmax(-1)
        tok_idx = tok_full[mask]
        plddt_t = out.get("plddt")
        if plddt_t is not None:
            # Boltz-2 outputs pLDDT in [0, 1]; scale to [0, 100] B-factors.
            plddt_tok = plddt_t.detach().cpu().float().numpy() * 100.0
            plddt_all = plddt_tok[:, tok_idx]
        else:
            plddt_all = np.full(xyz_all.shape[:2], 50.0, dtype=np.float32)
        ranks_t = out.get("confidence_score")
        if ranks_t is not None:
            ranks = ranks_t.detach().cpu().float().numpy().reshape(-1)
            ranking_metric = "confidence_score"
        else:
            ranks = plddt_all.mean(axis=1) / 100.0
            ranking_metric = "mean_plddt_proxy"
        chars_codes = batch["ref_atom_name_chars"][0].detach().cpu().numpy().argmax(-1)[mask]
        atom_names = _decode_atom_names(chars_codes)
        elem_z = batch["ref_element"][0].detach().cpu().numpy().argmax(-1)[mask].astype(np.int64)
        asym_tok = batch["asym_id"][0].detach().cpu().numpy().astype(np.int64)
        ent_tok = batch["entity_id"][0].detach().cpu().numpy().astype(np.int64)
        res_tok = batch["residue_index"][0].detach().cpu().numpy().astype(np.int64)
        aa_tok = batch["res_type"][0].detach().cpu().numpy().argmax(-1).astype(np.int64)
        comp_tok = [STD_AA3_LIST[i - 2] if 2 <= int(i) < 22 else "UNK" for i in aa_tok]
        valid_tok_mask = (
            batch["token_pad_mask"][0].detach().cpu().numpy().astype(bool).reshape(-1)
            if "token_pad_mask" in batch
            else np.ones(asym_tok.shape[0], dtype=bool)
        )
    else:
        mask = batch["atom_mask"].detach().cpu().numpy().astype(bool)
        xyz_all = out["atom_positions_predicted"].detach().cpu().float().numpy()[:, mask]
        tok_idx = batch["atom_to_token_index"].detach().cpu().numpy()[mask].astype(np.int64)
        plddt_logits = out.get("plddt_logits")
        if plddt_logits is not None:
            logits = plddt_logits.detach().cpu().float()
            nbins = logits.shape[-1]
            centers = (torch.arange(nbins, dtype=torch.float32) + 0.5) / float(nbins) * 100.0
            plddt_all = (torch.softmax(logits, dim=-1) * centers).sum(-1).numpy()[:, mask]
        else:
            plddt_all = np.full(xyz_all.shape[:2], 50.0, dtype=np.float32)
        ranks = plddt_all.mean(axis=1) / 100.0
        ranking_metric = "mean_plddt_proxy"
        chars_codes = batch["ref_atom_name_chars"].detach().cpu().numpy().argmax(-1)[mask]
        atom_names = _decode_atom_names(chars_codes)
        # OpenFold3 one-hot encodes atomic numbers 0-based (index = Z - 1, width 119); map active slots to Z.
        raw_elem = batch["ref_element"].detach().cpu().numpy()[mask]
        elem_z = np.where(raw_elem.max(-1) > 0, raw_elem.argmax(-1).astype(np.int64) + 1, 0)
        asym_tok = batch["asym_id"].detach().cpu().numpy().astype(np.int64)
        ent_tok = batch["entity_id"].detach().cpu().numpy().astype(np.int64)
        res_tok = batch["residue_index"].detach().cpu().numpy().astype(np.int64)
        aa_tok = batch["restype"].detach().cpu().numpy().argmax(-1).astype(np.int64)
        comp_tok = [OF3_RESTYPE_TO_COMP.get(int(i), "UNK") for i in aa_tok]
        valid_tok_mask = (
            batch["token_mask"].detach().cpu().numpy().astype(bool).reshape(-1)
            if "token_mask" in batch
            else np.ones(asym_tok.shape[0], dtype=bool)
        )

    return {
        "xyz": xyz_all,
        "plddt": plddt_all,
        "ranks": ranks,
        "ranking_metric": ranking_metric,
        "tok_idx": tok_idx,
        "atom_names": atom_names,
        "elem_z": elem_z,
        "asym_tok": asym_tok,
        "ent_tok": ent_tok,
        "res_tok": res_tok,
        "comp_tok": comp_tok,
        "valid_tok_mask": valid_tok_mask,
    }


def _chain_label_for_int(idx: int) -> str:
    n = max(1, int(idx))
    chars = []
    while n > 0:
        n -= 1
        chars.append(chr(n % 26 + ord("A")))
        n //= 26
    return "".join(reversed(chars))


def resolve_token_metadata(
    payload: Mapping[str, Any],
    fold_input_path: Path | None,
) -> tuple[list[tuple[str, str, str, str]], int]:
    """Resolve per-token ``(asym_id, entity_id, seq_id, comp_id)`` and real token count across padded/0-based batches."""
    n_tok = int(payload["asym_tok"].shape[0])
    valid_mask = np.asarray(payload.get("valid_tok_mask", np.ones(n_tok, dtype=bool)), dtype=bool).reshape(-1)
    if valid_mask.shape[0] != n_tok:
        valid_mask = np.ones(n_tok, dtype=bool)
    valid_indices = np.flatnonzero(valid_mask)
    n_real = int(valid_indices.size) if valid_indices.size > 0 else n_tok

    fi_meta = _expand_fold_input_tokens(fold_input_path)
    if fi_meta is not None and len(fi_meta) == n_real:
        tok_meta: list[tuple[str, str, str, str]] = [("A", "1", "1", "UNK")] * n_tok
        iter_indices = valid_indices if valid_indices.size == n_real else np.arange(n_tok)
        for k, idx in enumerate(iter_indices):
            tok_meta[int(idx)] = fi_meta[k]
        return tok_meta, n_real

    asym_all = payload["asym_tok"]
    ent_all = payload["ent_tok"]
    res_all = payload["res_tok"]
    sel = valid_indices if valid_indices.size > 0 else np.arange(n_tok)
    zero_asym = sel.size > 0 and int(asym_all[sel].min()) == 0
    zero_ent = sel.size > 0 and int(ent_all[sel].min()) == 0
    zero_res_by_chain: dict[int, bool] = {}
    for idx in sel:
        aid_i = int(asym_all[idx])
        r_i = int(res_all[idx])
        if aid_i not in zero_res_by_chain:
            zero_res_by_chain[aid_i] = r_i == 0
        elif r_i == 0:
            zero_res_by_chain[aid_i] = True

    tok_meta = []
    per_chain_counter: dict[int, int] = {}
    last_res_raw: dict[int, int] = {}
    for t in range(n_tok):
        aid = int(asym_all[t])
        eid = int(ent_all[t])
        rraw = int(res_all[t])
        chain_num = (aid + 1) if zero_asym else max(1, aid)
        ent_num = (eid + 1) if zero_ent else max(1, eid)
        if aid not in per_chain_counter:
            per_chain_counter[aid] = 1
        elif rraw != last_res_raw[aid]:
            per_chain_counter[aid] += 1
        last_res_raw[aid] = rraw
        if zero_res_by_chain.get(aid, False):
            res_num = rraw + 1
        else:
            res_num = rraw if rraw > 0 else per_chain_counter[aid]
        tok_meta.append((_chain_label_for_int(chain_num), str(max(1, ent_num)), str(res_num), payload["comp_tok"][t]))
    return tok_meta, n_real


def write_predicted_structures(
    *,
    model_name: str,
    case_name: str,
    seed: int,
    batch: Mapping[str, torch.Tensor],
    out: Mapping[str, Any],
    structures_dir: Path,
    fold_input_path: Path | None = None,
    top_coords_path: Path | None = None,
) -> dict[str, Any]:
    """Write heavy-atom mmCIF files, ``<case>_ranking_scores.csv``, and optional ``top_coords.npz``."""
    payload = _extract_model_structure_payload(model_name, batch, out)
    xyz_all = payload["xyz"]
    plddt_all = payload["plddt"]
    ranks = payload["ranks"]
    tok_idx = payload["tok_idx"]
    raw_names = payload["atom_names"]
    elem_z = payload["elem_z"]

    tok_meta, n_real = resolve_token_metadata(payload, fold_input_path)

    # Track per-token atom offsets only for fallback names on synthetic batches.
    atom_names: list[str] = []
    atom_elems: list[str] = []
    per_tok_seen: dict[int, int] = {}
    for a_i, raw_name in enumerate(raw_names):
        t = int(tok_idx[a_i])
        offset = per_tok_seen.get(t, 0)
        per_tok_seen[t] = offset + 1
        if raw_name and CIF_NAME_RE.match(raw_name):
            aname = raw_name
        else:
            aname = FALLBACK_BACKBONE_ATOMS[offset] if offset < len(FALLBACK_BACKBONE_ATOMS) else f"X{offset}"
        z = int(elem_z[a_i])
        sym = ATOMIC_SYMBOLS.get(z)
        if sym is None:
            sym = aname[0] if aname and aname[0].isalpha() else "C"
        atom_names.append(aname)
        atom_elems.append(sym)

    run_dir = structures_dir / case_name
    run_dir.mkdir(parents=True, exist_ok=True)
    header_lines = [
        f"data_{case_name}",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    n_samples = int(xyz_all.shape[0])
    n_atoms = int(xyz_all.shape[1])
    ranking_rows: list[tuple[int, int, float]] = []
    sample_cifs: list[str] = []
    for s_idx in range(n_samples):
        sample_dir = run_dir / f"seed-{seed}_sample-{s_idx}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        cif_path = sample_dir / f"{case_name}_seed-{seed}_sample-{s_idx}_model.cif"
        xyz = xyz_all[s_idx]
        plddt = plddt_all[s_idx]
        lines = list(header_lines)
        for a_i in range(n_atoms):
            asym, ent, seq_s, comp = tok_meta[int(tok_idx[a_i])]
            qname = _quote_cif(atom_names[a_i])
            group_pdb = "ATOM" if comp in STD_POLYMER_COMPS else "HETATM"
            lines.append(
                f"{group_pdb} {a_i + 1} {atom_elems[a_i]} {qname} . {comp} {asym} {ent} {seq_s} ? "
                f"{float(xyz[a_i, 0]):.6f} {float(xyz[a_i, 1]):.6f} {float(xyz[a_i, 2]):.6f} "
                f"1.00 {float(plddt[a_i]):.2f} {seq_s} {comp} {asym} {qname} 1"
            )
        lines.append("#")
        cif_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        sample_cifs.append(str(cif_path))
        raw_r = float(ranks[s_idx]) if s_idx < len(ranks) else 0.0
        r_score = raw_r if math.isfinite(raw_r) else 0.0
        ranking_rows.append((seed, s_idx, r_score))

    csv_path = run_dir / f"{case_name}_ranking_scores.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["seed", "sample", "ranking_score"])
        for s_v, smp_v, r_v in ranking_rows:
            writer.writerow([s_v, smp_v, f"{r_v:.6f}"])

    if n_samples:
        top_idx = int(
            max(
                range(n_samples),
                key=lambda idx: float(ranks[idx]) if (idx < len(ranks) and math.isfinite(float(ranks[idx]))) else float("-inf"),
            )
        )
    else:
        top_idx = 0
    if top_coords_path is not None and n_samples > 0:
        top_coords_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(top_coords_path, coords=xyz_all[top_idx].astype(np.float32))

    return {
        "structure_root": str(run_dir),
        "ranking_csv": str(csv_path),
        "sample_cifs": sample_cifs,
        "top_sample": top_idx,
        "ranking_score": ranking_rows[top_idx][2] if ranking_rows else None,
        "ranking_metric": payload["ranking_metric"],
        "real_tokens": n_real,
        "real_atoms": n_atoms,
    }


# ------------------------------------------------------------------ Single-Cell Execution (--worker)


def _make_resfold_cfg(args, arm) -> ResFoldConfig:
    assert arm.residual_pair_format is not None and arm.packed_cache is not None
    return ResFoldConfig(
        residual_pair_format=arm.residual_pair_format,
        packed_cache=arm.packed_cache,
        r_cut=args.r_cut,
        sigma_cut=args.sigma_cut,
        res_keep_frac=args.res_keep_frac,
        tier_int4_frac=args.tier_int4_frac if arm.tier_int4_frac is None else arm.tier_int4_frac,
        tier_u2_3d_frac=args.tier_u2_3d_frac if arm.tier_u2_3d_frac is None else arm.tier_u2_3d_frac,
        band_rows=args.band_rows,
        trimul_band_rows=args.trimul_band,
        backend=args.backend,
    )


def _make_virtualfold_cfg(args, arm) -> VirtualFoldConfig:
    return VirtualFoldConfig(
        backend=args.backend,
        pair_dtype=torch.bfloat16,
        l_orb_dtype=torch.bfloat16,
        band_rows=args.band_rows,
        trimul_band_rows=args.trimul_band,
        force_ooc=bool(arm.force_ooc),
        diffusion_allow_tf32=arm.diffusion_allow_tf32,
    )


_COMM_SCALAR_KEYS = (
    "h2d_gib",
    "d2h_gib",
    "total_gib",
    "load_s",
    "store_s",
    "copy_s",
    "h2d_gib_per_s",
    "d2h_gib_per_s",
    "total_gib_per_s",
    "h2d_util_pct",
    "d2h_util_pct",
    "stall_s",
    "ring_end_wait_s",
    "host_wait_s",
    "page_lock_s",
    "pack_s",
    "unpack_s",
    "unpack_hi_s",
    "quant_s",
    "cpu_pack_s",
    "exposed_wait_s",
    "wait_pct_of_wall",
    "quant_pct_of_wall",
    "cpu_pack_pct_of_wall",
    "overlap_pct",
)


def _finite_or_none(val: Any, digits: int = 6) -> float | None:
    if val is None:
        return None
    f = float(val)
    return round(f, digits) if math.isfinite(f) else None


def _build_comm_metrics(
    *,
    h2d_gib: float,
    d2h_gib: float,
    load_s: float,
    store_s: float,
    copy_s: float,
    stall_s: float,
    ring_end_wait_s: float,
    host_wait_s: float,
    page_lock_s: float,
    pack_s: float = 0.0,
    unpack_s: float = 0.0,
    unpack_hi_s: float = 0.0,
    cpu_pack_s: float = 0.0,
    loads: int,
    stores: int,
    wall_s: float | None = None,
    pcie_peak_h2d_gib_per_s: float | None = None,
    pcie_peak_d2h_gib_per_s: float | None = None,
) -> dict[str, Any]:
    total_gib = h2d_gib + d2h_gib
    exposed_wait_s = stall_s + ring_end_wait_s + host_wait_s
    quant_s = pack_s + unpack_s + unpack_hi_s
    h2d_rate = h2d_gib / load_s if load_s > 0 else None
    d2h_rate = d2h_gib / store_s if store_s > 0 else None
    w_pos = float(wall_s) if wall_s is not None and float(wall_s) > 0 else None
    return {
        "h2d_gib": round(h2d_gib, 6),
        "d2h_gib": round(d2h_gib, 6),
        "total_gib": round(total_gib, 6),
        "load_s": round(load_s, 6),
        "store_s": round(store_s, 6),
        "copy_s": round(copy_s, 6),
        "h2d_gib_per_s": round(h2d_rate, 4) if h2d_rate is not None else None,
        "d2h_gib_per_s": round(d2h_rate, 4) if d2h_rate is not None else None,
        "total_gib_per_s": round(total_gib / copy_s, 4) if copy_s > 0 else None,
        "h2d_util_pct": (
            round(100.0 * h2d_rate / float(pcie_peak_h2d_gib_per_s), 4)
            if h2d_rate is not None and pcie_peak_h2d_gib_per_s is not None and float(pcie_peak_h2d_gib_per_s) > 0
            else None
        ),
        "d2h_util_pct": (
            round(100.0 * d2h_rate / float(pcie_peak_d2h_gib_per_s), 4)
            if d2h_rate is not None and pcie_peak_d2h_gib_per_s is not None and float(pcie_peak_d2h_gib_per_s) > 0
            else None
        ),
        "stall_s": round(stall_s, 6),
        "ring_end_wait_s": round(ring_end_wait_s, 6),
        "host_wait_s": round(host_wait_s, 6),
        "page_lock_s": round(page_lock_s, 6),
        "pack_s": round(pack_s, 6),
        "unpack_s": round(unpack_s, 6),
        "unpack_hi_s": round(unpack_hi_s, 6),
        "quant_s": round(quant_s, 6),
        "cpu_pack_s": round(cpu_pack_s, 6),
        "exposed_wait_s": round(exposed_wait_s, 6),
        "wait_pct_of_wall": round(100.0 * exposed_wait_s / w_pos, 4) if w_pos is not None else None,
        "quant_pct_of_wall": round(100.0 * quant_s / w_pos, 4) if w_pos is not None else None,
        "cpu_pack_pct_of_wall": round(100.0 * cpu_pack_s / w_pos, 4) if w_pos is not None else None,
        "overlap_pct": round(100.0 * max(0.0, copy_s - stall_s) / copy_s, 4) if copy_s > 0 else None,
        "loads": int(loads),
        "stores": int(stores),
    }


def summarize_communication(
    recorder: offload_events.Recorder | None,
    seg_to_phase: Mapping[str, str],
    wall_s: float | None,
    diffusion_telemetry: Mapping[str, Any] | None = None,
    *,
    pcie_peak_h2d_gib_per_s: float | None = None,
    pcie_peak_d2h_gib_per_s: float | None = None,
) -> dict[str, Any]:
    """Summarize Host-GPU copy volume, achieved fetch/store rates, and exposed wait stalls."""
    tel = diffusion_telemetry or {}
    active_frac = _finite_or_none(tel.get("mean_active_tile_frac"), 6)
    tel_bytes = tel.get("pcie_h2d_bytes")
    tel_gib = round(float(tel_bytes) / GIB, 6) if tel_bytes is not None else None

    if recorder is None:
        return {
            "enabled": False,
            **dict.fromkeys(_COMM_SCALAR_KEYS, None),
            "loads": 0,
            "stores": 0,
            "by_phase": {},
            "by_item": {},
            "diffusion_active_tile_frac": active_frac,
            "diffusion_telemetry_h2d_gib": tel_gib,
        }

    def _map_seg(seg: str) -> str:
        if seg in seg_to_phase:
            return str(seg_to_phase[seg])
        return "cleanup" if seg.startswith("seg_") else str(seg)

    raw_sum = recorder.summary()
    raw_items = recorder.items()
    raw_over = recorder.overhead()
    phase_acc: dict[str, dict[str, float | int]] = {}
    all_segs = tuple(dict.fromkeys((*raw_sum.keys(), *raw_over.keys())))
    for seg in all_segs:
        vals = raw_sum.get(seg, {})
        ovals = raw_over.get(seg, {})
        ph = _map_seg(seg)
        acc = phase_acc.setdefault(
            ph,
            {
                "h2d_gib": 0.0,
                "d2h_gib": 0.0,
                "load_s": 0.0,
                "store_s": 0.0,
                "copy_s": 0.0,
                "stall_s": 0.0,
                "ring_end_wait_s": 0.0,
                "host_wait_s": 0.0,
                "page_lock_s": 0.0,
                "pack_s": 0.0,
                "unpack_s": 0.0,
                "unpack_hi_s": 0.0,
                "cpu_pack_s": 0.0,
                "loads": 0,
                "stores": 0,
            },
        )
        acc["h2d_gib"] = float(acc["h2d_gib"]) + float(vals.get("gib_loaded", 0.0))
        acc["d2h_gib"] = float(acc["d2h_gib"]) + float(vals.get("gib_stored", 0.0))
        acc["load_s"] = float(acc["load_s"]) + float(vals.get("load_s", 0.0))
        acc["store_s"] = float(acc["store_s"]) + float(vals.get("store_s", 0.0))
        acc["copy_s"] = float(acc["copy_s"]) + float(vals.get("copy_s", 0.0))
        acc["stall_s"] = float(acc["stall_s"]) + float(vals.get("stall_s", 0.0))
        acc["ring_end_wait_s"] = float(acc["ring_end_wait_s"]) + float(vals.get("ring_end_wait_s", 0.0))
        acc["host_wait_s"] = float(acc["host_wait_s"]) + float(vals.get("host_wait_s", 0.0))
        acc["page_lock_s"] = float(acc["page_lock_s"]) + float(vals.get("page_lock_s", 0.0))
        acc["pack_s"] = float(acc["pack_s"]) + float(ovals.get("pack_s", 0.0))
        acc["unpack_s"] = float(acc["unpack_s"]) + float(ovals.get("unpack_s", 0.0))
        acc["unpack_hi_s"] = float(acc["unpack_hi_s"]) + float(ovals.get("unpack_hi_s", 0.0))
        acc["cpu_pack_s"] = float(acc["cpu_pack_s"]) + float(ovals.get("cpu_pack_s", 0.0))
        acc["loads"] = int(acc["loads"]) + int(vals.get("loads", 0))
        acc["stores"] = int(acc["stores"]) + int(vals.get("stores", 0))

    by_phase = {
        ph: _build_comm_metrics(
            **acc,  # type: ignore[arg-type]
            pcie_peak_h2d_gib_per_s=pcie_peak_h2d_gib_per_s,
            pcie_peak_d2h_gib_per_s=pcie_peak_d2h_gib_per_s,
        )
        for ph, acc in phase_acc.items()
    }
    totals = {
        k: (
            sum(int(a[k]) for a in phase_acc.values())
            if k in ("loads", "stores")
            else sum(float(a[k]) for a in phase_acc.values())
        )
        for k in (
            "h2d_gib", "d2h_gib", "load_s", "store_s", "copy_s",
            "stall_s", "ring_end_wait_s", "host_wait_s", "page_lock_s",
            "pack_s", "unpack_s", "unpack_hi_s", "cpu_pack_s", "loads", "stores",
        )
    }
    overall = _build_comm_metrics(
        **totals,  # type: ignore[arg-type]
        wall_s=wall_s,
        pcie_peak_h2d_gib_per_s=pcie_peak_h2d_gib_per_s,
        pcie_peak_d2h_gib_per_s=pcie_peak_d2h_gib_per_s,
    )

    item_acc: dict[str, dict[str, Any]] = {}
    for seg, items_map in raw_items.items():
        ph = _map_seg(seg)
        for (item, kind), stats in items_map.items():
            key = f"{ph}:{item}:{kind}"
            cur = item_acc.setdefault(key, {"copies": 0, "gib": 0.0, "copy_s": 0.0, "mins": [], "meds": []})
            cur["copies"] += int(stats.get("copies", 0))
            cur["gib"] += float(stats.get("gib", 0.0))
            cur["copy_s"] += float(stats.get("copy_s", 0.0))
            mn = _finite_or_none(stats.get("min_gib_per_s"), 4)
            md = _finite_or_none(stats.get("median_gib_per_s"), 4)
            if mn is not None:
                cur["mins"].append(mn)
            if md is not None:
                cur["meds"].append(md)

    by_item: dict[str, dict[str, Any]] = {}
    for key, cur in item_acc.items():
        gib_val = float(cur["gib"])
        c_s = float(cur["copy_s"])
        by_item[key] = {
            "copies": int(cur["copies"]),
            "gib": round(gib_val, 6),
            "copy_s": round(c_s, 6),
            "gib_per_s": round(gib_val / c_s, 4) if c_s > 0 else None,
            "min_gib_per_s": min(cur["mins"]) if cur["mins"] else None,
            "median_gib_per_s": round(statistics_median(cur["meds"]), 4) if cur["meds"] else None,
        }

    return {
        "enabled": True,
        **overall,
        "by_phase": by_phase,
        "by_item": by_item,
        "diffusion_active_tile_frac": active_frac,
        "diffusion_telemetry_h2d_gib": tel_gib,
    }


def _aggregate_comm_repeats(exec_comm: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not exec_comm:
        return summarize_communication(None, {}, None, None)

    def _med_key(items: Sequence[Mapping[str, Any]], key: str, digits: int = 6) -> float | None:
        vals = [float(x[key]) for x in items if x.get(key) is not None]
        if not vals:
            return None
        return round(statistics_median(vals), digits)

    enabled = any(bool(x.get("enabled")) for x in exec_comm)
    out: dict[str, Any] = {"enabled": enabled}
    for key in _COMM_SCALAR_KEYS:
        digits = 4 if key.endswith("_per_s") or "_pct" in key else 6
        out[key] = _med_key(exec_comm, key, digits) if enabled else None
    out["loads"] = int(round(statistics_median([int(x.get("loads", 0)) for x in exec_comm]))) if enabled else 0
    out["stores"] = int(round(statistics_median([int(x.get("stores", 0)) for x in exec_comm]))) if enabled else 0

    phase_names = tuple(dict.fromkeys(p for c in exec_comm for p in (c.get("by_phase") or {})))
    by_phase: dict[str, dict[str, Any]] = {}
    for ph in phase_names:
        ph_docs = [c["by_phase"][ph] for c in exec_comm if ph in (c.get("by_phase") or {})]
        ph_out: dict[str, Any] = {}
        for key in _COMM_SCALAR_KEYS:
            if key in ("wait_pct_of_wall", "quant_pct_of_wall", "cpu_pack_pct_of_wall"):
                continue
            digits = 4 if key.endswith("_per_s") or key.endswith("_pct") else 6
            ph_out[key] = _med_key(ph_docs, key, digits)
        ph_out["wait_pct_of_wall"] = None
        ph_out["quant_pct_of_wall"] = None
        ph_out["cpu_pack_pct_of_wall"] = None
        ph_out["loads"] = int(round(statistics_median([int(d.get("loads", 0)) for d in ph_docs])))
        ph_out["stores"] = int(round(statistics_median([int(d.get("stores", 0)) for d in ph_docs])))
        by_phase[ph] = ph_out
    out["by_phase"] = by_phase if enabled else {}
    out["by_item"] = dict(exec_comm[-1].get("by_item") or {}) if enabled else {}
    out["diffusion_active_tile_frac"] = _med_key(exec_comm, "diffusion_active_tile_frac", 6)
    out["diffusion_telemetry_h2d_gib"] = _med_key(exec_comm, "diffusion_telemetry_h2d_gib", 6)
    return out


def _cpu_generator(seed: int) -> torch.Generator:
    """Return a CPU-seeded generator so draws match across GPU architectures."""
    return torch.Generator(device="cpu").manual_seed(int(seed))


def _execute_one_forward(
    model_name: str,
    params,
    config,
    batch: dict[str, torch.Tensor],
    arm,
    args,
    device: torch.device,
    *,
    trace_out: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], e2e_driver._PhaseTracker, dict[str, Any] | None, float, dict[str, Any]]:
    e2e_driver._validate_model_arm(model_name, arm)
    tracker = e2e_driver._PhaseTracker(device)
    telemetry: dict[str, Any] = {}
    plan_dict: dict[str, Any] | None = None
    use_comm = device.type == "cuda" and not bool(getattr(args, "no_comm_events", False))
    recorder = offload_events.Recorder() if use_comm else None
    sampler = (
        timeline_trace.TimelineSampler(device, interval_s=float(getattr(args, "trace_interval_s", 0.1)))
        if trace_out is not None
        else None
    )
    seg_idx = [0]
    seg_to_phase: dict[str, str] = {}

    def mark_phase(name: str) -> None:
        norm = _normalize_phase_name(name)
        tracker.mark(name)
        if sampler is not None:
            sampler.mark_phase_end(norm)
        if recorder is not None:
            seg_to_phase[f"seg_{seg_idx[0]}"] = norm
            seg_idx[0] += 1
            recorder.phase(f"seg_{seg_idx[0]}")

    prev_rec = offload_events.set_recorder(recorder) if recorder is not None else None
    try:
        t0 = time.perf_counter()
        tracker.start_run()
        if sampler is not None:
            sampler.start(initial_phase="trunk" if model_name == "af3" else "embedding")
        if recorder is not None:
            recorder.phase("seg_0")

        if arm.virtualfold:
            cfg = _make_virtualfold_cfg(args, arm)
            if model_name == "af3":
                gen = _cpu_generator(args.seed)
                out = af3_virtualfold_fold(
                    params,
                    batch,
                    cfg,
                    config=config,
                    num_recycles=args.recycles,
                    num_samples=args.samples,
                    steps=args.steps,
                    generator=gen,
                    on_phase=mark_phase,
                )
            else:
                # Keep all MSA rows (msa_indices=None) to match native boltz predict and bioir-boltz2.
                draws = boltz2_dm.SamplerDraws(generator=_cpu_generator(args.seed + 1))
                out = boltz2_virtualfold_fold(
                    params,
                    batch,
                    cfg,
                    config=config,
                    recycling_steps=args.recycles,
                    sampling_steps=args.steps,
                    samples=args.samples,
                    msa_indices=None,
                    draws=draws,
                    phase_hook=mark_phase,
                )
            telemetry = dict(out.get("virtualfold_telemetry") or {})
            plan_dict = telemetry.get("plan") if isinstance(telemetry.get("plan"), dict) else None
        elif arm.residual_pair_format is None:
            # control_bf16 legacy offload baseline
            if model_name == "af3":
                policy = FastPolicy(
                    backend=args.backend, dtype=torch.bfloat16, band_rows=args.band_rows, trimul_band_rows=args.trimul_band
                )
                model = AF3Model(
                    params, config, AF3PrecisionPolicy("official"), fast_policy=policy,
                    offload_whole_trunk=True, offload_whole_chained=True,
                )
                sampling: dict[str, Any] = {
                    "num_steps": args.steps, "num_samples": args.samples, "attention_backend": args.backend,
                    "token_bias_projection": "triton", "band_rows": args.band_rows, "offload_whole": True,
                    "cache_dtype": torch.bfloat16,
                }
                gen = _cpu_generator(args.seed)
                gathers = model.atom_gathers(batch)
                embeddings = model.run_trunk(batch, num_recycles=args.recycles, generator=gen, gathers=gathers)
                mark_phase("trunk")
                if gathers is not None:
                    sampling.setdefault("gathers", gathers)
                sampling["generator"] = gen
                try:
                    diff_out = model.sample_diffusion(batch, embeddings, **sampling)
                    mark_phase("diffusion")
                    restore_pair(embeddings, embeddings["single"].device)
                    confidence = model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                    distogram = model.distogram_head(batch, embeddings)
                    out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
                    out.update(model.confidence_scores(batch, confidence))
                    mark_phase("heads")
                finally:
                    close_pair(embeddings)
            elif model_name == "boltz2":
                precision = boltz2_model.Boltz2Precision(
                    "native", backend=args.backend, band_rows=args.band_rows, trimul_band_rows=args.trimul_band
                )
                offload = parse_offload("pair:trunk+diffusion+confidence", BOLTZ2_RULES, mode="recompute")
                # Keep all MSA rows (msa_indices=None) to match native boltz predict and bioir-boltz2.
                draws = boltz2_dm.SamplerDraws(generator=_cpu_generator(args.seed + 1))
                out = boltz2_model.fold(
                    params, batch, recycling_steps=args.recycles, sampling_steps=args.steps, samples=args.samples,
                    msa_indices=None, draws=draws, mode="recompute", precision=precision, config=config,
                    offload=offload, phase_hook=mark_phase,
                )
            else:
                policy = FastPolicy(
                    backend=args.backend, dtype=torch.bfloat16, band_rows=args.band_rows, trimul_band_rows=args.trimul_band
                )
                offload = parse_offload("pair:trunk+diffusion+confidence", OF3_RULES, mode="recompute")
                draws = OF3Draws(generator=_cpu_generator(args.seed + 1))
                out = openfold3_model.fold(
                    params, batch, policy=policy, mode="recompute", offload=offload,
                    num_recycles=args.recycles, num_samples=args.samples, steps=args.steps,
                    draws=draws, config=config, heads=True, on_phase=mark_phase,
                )
        else:
            cfg = _make_resfold_cfg(args, arm)
            n = e2e_driver._batch_tokens(model_name, batch)
            channels = 128 if model_name != "openfold3" else int(config.c_z)
            plan_dict = asdict(cfg.resolve_plan(n, device, channels=channels))
            if model_name == "af3":
                gen = _cpu_generator(args.seed)
                out = af3_resfold_fold(
                    params, batch, cfg, config=config, num_recycles=args.recycles, num_samples=args.samples,
                    steps=args.steps, generator=gen, on_phase=mark_phase, packed_telemetry_out=telemetry,
                )
            elif model_name == "boltz2":
                # Keep all MSA rows (msa_indices=None) to match native boltz predict and bioir-boltz2.
                draws = boltz2_dm.SamplerDraws(generator=_cpu_generator(args.seed + 1))
                out = boltz2_model.resfold_fold(
                    params, batch, cfg, config=config, recycling_steps=args.recycles, sampling_steps=args.steps,
                    samples=args.samples, msa_indices=None, draws=draws, phase_hook=mark_phase,
                    packed_telemetry_out=telemetry,
                )
            else:
                draws = OF3Draws(generator=_cpu_generator(args.seed + 1))
                out = openfold3_model.resfold_fold(
                    params, batch, cfg, config=config, num_recycles=args.recycles, num_samples=args.samples,
                    steps=args.steps, draws=draws, heads=True, on_phase=mark_phase, packed_telemetry_out=telemetry,
                )

        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        if sampler is not None:
            sampler.stop()
        comm = summarize_communication(recorder, seg_to_phase, wall, None if arm.virtualfold else telemetry)
        if trace_out is not None and sampler is not None:
            raw_events = recorder.timeline(seg_to_phase) if recorder is not None else None
            trace_out.clear()
            trace_out.update(
                {
                    "samples": list(sampler.samples),
                    "phase_spans": list(sampler.phase_spans),
                    "raw_events": raw_events,
                    "wall_s": float(wall),
                }
            )
        return out, telemetry, tracker, plan_dict, wall, comm
    finally:
        if sampler is not None:
            sampler.stop()
        if recorder is not None:
            offload_events.set_recorder(prev_rec)


def _verify_cell_arm(arm, steps: int, coords: torch.Tensor, telemetry: Mapping[str, Any]) -> tuple[dict[str, bool], bool]:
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
            "telemetry_base_positive": True,
            "telemetry_tier_counts_ok": True,
        }
    else:
        base_bytes = int(telemetry.get("gpu_base_nbytes", 0)) + int(telemetry.get("host_base_nbytes", 0))
        checks = {
            "coords_finite": coords_finite,
            "telemetry_present": bool(telemetry),
            "telemetry_fmt_match": telemetry.get("fmt") == arm.packed_cache,
            "telemetry_steps_ok": int(telemetry.get("steps_total", 0)) >= steps,
            # Bases move to pinned host memory when packed_bases='host' (e.g. N >= 16k).
            "telemetry_base_positive": base_bytes > 0,
            "telemetry_tier_counts_ok": (
                isinstance(telemetry.get("tier_counts"), dict) if arm.packed_cache == "u2max-3d-tiered" else True
            ),
        }
    return checks, all(checks.values())


def _cell_config_signature(args, arm_name: str, case: CaseSpec, seed: int) -> dict[str, Any]:
    arm = e2e_driver.ARM_SPECS[arm_name]
    eff_i4 = args.tier_int4_frac if arm.tier_int4_frac is None else arm.tier_int4_frac
    eff_u2 = args.tier_u2_3d_frac if arm.tier_u2_3d_frac is None else arm.tier_u2_3d_frac
    sig: dict[str, Any] = {
        "model": args.model,
        "arm": arm_name,
        "backend": args.backend,
        "release": args.release if args.model == "openfold3" else None,
        "case": case.name,
        "tokens": case.tokens,
        "seed": int(seed),
        "rng_device": "cpu",
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "synthetic": bool(args.synthetic),
        "r_cut": float(args.r_cut),
        "sigma_cut": float(args.sigma_cut),
        "res_keep_frac": args.res_keep_frac,
        "tier_int4_frac": float(eff_i4),
        "tier_u2_3d_frac": float(eff_u2),
        "comm_events": not bool(getattr(args, "no_comm_events", False)),
    }
    if arm.virtualfold:
        sig["virtualfold"] = True
        sig["force_ooc"] = bool(arm.force_ooc)
        if arm.diffusion_allow_tf32 is not None:
            sig["diffusion_allow_tf32"] = bool(arm.diffusion_allow_tf32)
    return sig


def _run_worker(args) -> int:
    args.model = args.worker_model
    args.seed = int(args.worker_seed)
    arm = e2e_driver.ARM_SPECS[args.worker_arm]
    e2e_driver._validate_model_arm(args.model, arm)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable for --device cuda")
    backend = e2e_driver._resolve_arm_backend(args.backend, arm, device)
    if backend in ("triton", "cute") and device.type != "cuda":
        raise RuntimeError(f"--backend {backend} requires CUDA")
    if backend == "cute":
        from src.kernels._cute_common import check_cute_device

        check_cute_device(device)
    args.backend = backend

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    if getattr(args, "resume", False) and status_path.is_file() and record_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "fit":
            return

    case = CaseSpec(
        name=args.worker_case,
        pdb_id=args.worker_pdb_id or None,
        tokens=int(args.worker_tokens),
        case_dir=None if not args.worker_fold_input else Path(args.worker_fold_input).parent,
        fold_input=Path(args.worker_fold_input) if args.worker_fold_input else None,
        reference_cif=Path(args.worker_ref_cif) if args.worker_ref_cif else None,
        af3_batch=Path(args.worker_batch) if (args.worker_batch and args.model == "af3") else None,
        boltz2_batch=Path(args.worker_batch) if (args.worker_batch and args.model == "boltz2") else None,
        openfold3_batch=Path(args.worker_batch) if (args.worker_batch and args.model == "openfold3") else None,
    )
    config_sig = _cell_config_signature(args, arm.name, case, args.seed)

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    gpu_bus = None
    gpu_total_gib = None
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        gpu_total_gib = round(float(torch.cuda.get_device_properties(idx).total_memory) / GIB, 3)
        try:
            gpu_bus = torch.cuda.get_device_pcibus_id(idx)
        except Exception:
            gpu_bus = os.environ.get("SF_CARD_BUS")

    base_record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "program": (
            f"virtualfold-{arm.name}"
            if arm.virtualfold
            else (f"resfold-{arm.name}" if arm.residual_pair_format else "streamfold-control-bf16")
        ),
        "resfold_commit": e2e_driver._git_commit(),
        "model": args.model,
        "arm": arm.name,
        "residual_pair_format": arm.residual_pair_format,
        "packed_cache": arm.packed_cache,
        "backend": backend,
        "case": case.name,
        "pdb_id": case.pdb_id,
        "tokens": case.tokens,
        "seed": int(args.seed),
        "rng_device": "cpu",
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_pci_bus": gpu_bus,
        "gpu_total_gib": gpu_total_gib,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "memory_region": "per_phase_reset_peak_memory_stats",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": int(args.warmup),
            "repeats": int(args.repeats),
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": config_sig,
        "reference_cif": str(case.reference_cif) if case.reference_cif else None,
        "fold_input": str(case.fold_input) if case.fold_input else None,
    }

    try:
        weights_path = e2e_driver._resolve_weights_path(args.model, args.weights, synthetic=args.synthetic)
        if not args.synthetic and weights_path is None:
            raise FileNotFoundError(f"real input requires --weights or the {args.model} weights env var")
        params, config = e2e_driver._load_model_params(args, device, weights_path)
        if args.synthetic:
            if args.model == "af3":
                batch = e2e_driver._synthetic_af3_batch(case.tokens, seed=args.seed)
            elif args.model == "boltz2":
                batch = e2e_driver._synthetic_boltz2_batch(case.tokens, seed=args.seed)
            else:
                batch = e2e_driver._synthetic_of3_batch(case.tokens, seed=args.seed)
            batch = e2e_driver._place_batch(args.model, batch, device)
            tokens_actual = case.tokens
        else:
            batch_path = case.batch_for(args.model)
            if batch_path is None or not batch_path.is_file():
                raise FileNotFoundError(f"missing {args.model} batch for case {case.name}: {batch_path}")
            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(args.model, batch_path, device)
            base_record["tokens"] = int(tokens_actual)
            base_record["bucket_tokens"] = int(tokens_actual)

        total_execs = (1 + int(args.repeats)) if args.warmup else int(args.repeats)
        exec_wall_s: list[float] = []
        exec_phases: list[dict[str, dict[str, float | None]]] = []
        exec_comm: list[dict[str, Any]] = []
        last_out: dict[str, Any] | None = None
        last_telemetry: dict[str, Any] = {}
        last_trace: dict[str, Any] | None = None
        plan_dict: dict[str, Any] | None = None
        checks: dict[str, bool] = {}

        for run_idx in range(total_execs):
            if run_idx > 0:
                last_out = None
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            capture_trace = bool(getattr(args, "trace_timeline", False)) and (run_idx == total_execs - 1)
            trace_buf: dict[str, Any] | None = {} if capture_trace else None
            out, tel, tracker, p_dict, wall, comm = _execute_one_forward(
                args.model, params, config, batch, arm, args, device, trace_out=trace_buf
            )
            if trace_buf is not None:
                last_trace = trace_buf
            norm_phases: dict[str, dict[str, float | None]] = {}
            for pname, pvals in tracker.phases.items():
                norm_phases[_normalize_phase_name(pname)] = pvals
            coords = e2e_driver._extract_coords(args.model, out)
            checks, passed = _verify_cell_arm(arm, args.steps, coords, tel)
            if not checks["coords_finite"]:
                raise ValueError("nonfinite coordinates produced in forward")
            if not passed:
                raise RuntimeError(f"verification check failed: {checks}")
            exec_wall_s.append(float(wall))
            exec_phases.append(norm_phases)
            exec_comm.append(comm)
            last_out = out
            last_telemetry = tel
            plan_dict = p_dict

        assert last_out is not None
        t_sum = timing_summary(exec_wall_s, warmup=bool(args.warmup))
        phase_keys = tuple(dict.fromkeys(k for p in exec_phases for k in p))
        phase_src = exec_phases[1:] if (args.warmup and len(exec_phases) > 1) else exec_phases
        comm_src = exec_comm[1:] if (args.warmup and len(exec_comm) > 1) else exec_comm
        comm_record = _aggregate_comm_repeats(comm_src)
        phase_seconds: dict[str, float | None] = {}
        phase_memory: dict[str, dict[str, float | None]] = {}
        for pk in phase_keys:
            secs = [float(p[pk]["seconds"]) for p in phase_src if pk in p and p[pk]["seconds"] is not None]
            allocs = [
                float(p[pk]["peak_allocated_gib"])
                for p in exec_phases
                if pk in p and p[pk]["peak_allocated_gib"] is not None
            ]
            resvs = [
                float(p[pk]["peak_reserved_gib"])
                for p in exec_phases
                if pk in p and p[pk]["peak_reserved_gib"] is not None
            ]
            phase_seconds[pk] = round(float(statistics_median(secs)), 6) if secs else None
            phase_memory[pk] = {
                "peak_allocated_gib": round(max(allocs), 6) if allocs else None,
                "peak_reserved_gib": round(max(resvs), 6) if resvs else None,
            }

        all_alloc = [
            v["peak_allocated_gib"]
            for p in exec_phases
            for v in p.values()
            if v["peak_allocated_gib"] is not None
        ]
        all_resv = [
            v["peak_reserved_gib"]
            for p in exec_phases
            for v in p.values()
            if v["peak_reserved_gib"] is not None
        ]

        struct_info: dict[str, Any] = {}
        if not args.no_write_structures:
            struct_info = write_predicted_structures(
                model_name=args.model,
                case_name=case.name,
                seed=int(args.seed),
                batch=batch,
                out=last_out,
                structures_dir=cell_dir / "structures",
                fold_input_path=case.fold_input,
                top_coords_path=cell_dir / "top_coords.npz",
            )

        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "memory_plan": plan_dict,
            "atoms": struct_info.get("real_atoms"),
            "timing": t_sum,
            "phase_seconds": phase_seconds,
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phase_memory": phase_memory,
            "host_peak_rss_gib": _host_peak_rss_gib(),
            "communication": comm_record,
            "checks": checks,
            "coords_finite": True,
            "diffusion_telemetry": None if arm.virtualfold else (last_telemetry or None),
            "virtualfold_telemetry": (last_telemetry or None) if arm.virtualfold else None,
            "structures": struct_info or None,
        }
        _write_json_atomic(record_path, record)
        if last_trace is not None:
            timeline_payload = timeline_trace.build_timeline_payload(
                meta={
                    "model": args.model,
                    "arm": arm.name,
                    "case": case.name,
                    "pdb_id": case.pdb_id,
                    "tokens": record["tokens"],
                    "bucket_tokens": record["bucket_tokens"],
                    "seed": int(args.seed),
                    "backend": args.backend,
                    "gpu_name": gpu_name,
                    "gpu_total_gib": gpu_total_gib,
                    "resfold_commit": record["resfold_commit"],
                    "recycles": int(args.recycles),
                    "steps": int(args.steps),
                    "samples": int(args.samples),
                    "comm_overlap_pct": comm_record.get("overlap_pct"),
                    "comm_exposed_wait_s": comm_record.get("exposed_wait_s"),
                    "comm_quant_s": comm_record.get("quant_s"),
                    "comm_cpu_pack_s": comm_record.get("cpu_pack_s"),
                },
                samples=last_trace["samples"],
                phase_spans=last_trace["phase_spans"],
                raw_events=last_trace["raw_events"],
                wall_s=last_trace["wall_s"],
                bin_s=1.0,
                window_s=1.5,
            )
            _write_json_atomic(cell_dir / "timeline.json", timeline_payload)
        _write_json_atomic(
            status_path,
            {
                "schema_version": SCHEMA_VERSION,
                "status": "fit",
                "failure_class": None,
                "first_error_line": None,
                "tokens": record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": config_sig,
                "record_path": str(record_path),
            },
        )
        return 0
    except BaseException as exc:
        fclass, fline = classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        alloc_now = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6) if device.type == "cuda" else None
        resv_now = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6) if device.type == "cuda" else None
        record = {
            **base_record,
            "status": status,
            "failure_class": fclass,
            "first_error_line": fline,
            "timing": timing_summary([], warmup=bool(args.warmup)),
            "phase_seconds": {},
            "memory": {"peak_allocated_gib": alloc_now, "peak_reserved_gib": resv_now},
            "phase_memory": {},
            "host_peak_rss_gib": _host_peak_rss_gib(),
            "coords_finite": False,
        }
        _write_json_atomic(record_path, record)
        if last_trace is not None:
            timeline_payload = timeline_trace.build_timeline_payload(
                meta={
                    "model": args.model,
                    "arm": arm.name,
                    "case": case.name,
                    "pdb_id": case.pdb_id,
                    "tokens": record["tokens"],
                    "bucket_tokens": record["bucket_tokens"],
                    "seed": int(args.seed),
                    "backend": args.backend,
                    "gpu_name": gpu_name,
                    "gpu_total_gib": gpu_total_gib,
                    "resfold_commit": record["resfold_commit"],
                    "recycles": int(args.recycles),
                    "steps": int(args.steps),
                    "samples": int(args.samples),
                    "comm_overlap_pct": comm_record.get("overlap_pct"),
                    "comm_exposed_wait_s": comm_record.get("exposed_wait_s"),
                    "comm_quant_s": comm_record.get("quant_s"),
                    "comm_cpu_pack_s": comm_record.get("cpu_pack_s"),
                },
                samples=last_trace["samples"],
                phase_spans=last_trace["phase_spans"],
                raw_events=last_trace["raw_events"],
                wall_s=last_trace["wall_s"],
                bin_s=1.0,
                window_s=1.5,
            )
            _write_json_atomic(cell_dir / "timeline.json", timeline_payload)
        _write_json_atomic(
            status_path,
            {
                "schema_version": SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "tokens": base_record["tokens"],
                "gpu_name": gpu_name,
                "config_signature": config_sig,
                "record_path": str(record_path),
            },
        )
        print(f"WORKER_FAILED [{status}] {args.model}/{arm.name}/{case.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def statistics_median(values: Sequence[float]) -> float:
    import statistics

    return float(statistics.median(values))


# ------------------------------------------------------------------ Subprocess Supervisor


def _run_cell_subprocess(
    *,
    args,
    model_name: str,
    arm_name: str,
    case: CaseSpec,
    seed: int,
    cell_dir: Path,
) -> dict[str, Any]:
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    wl = _effective_workload(args, model_name)
    arm_spec = e2e_driver.ARM_SPECS[arm_name]
    arm_backend = e2e_driver._resolve_arm_backend(args.backend, arm_spec, torch.device(args.device))
    w_args = argparse.Namespace(**vars(args))
    w_args.model = model_name
    w_args.backend = arm_backend
    w_args.recycles = wl["recycles"]
    w_args.steps = wl["steps"]
    w_args.samples = wl["samples"]
    expected_sig = _cell_config_signature(w_args, arm_name, case, seed)

    if status_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if args.resume and existing.get("status") == "fit" and record_path.is_file():
            stored_sig = existing.get("config_signature")
            if stored_sig != expected_sig:
                raise RuntimeError(
                    f"--resume config mismatch in {cell_dir}: stored {stored_sig!r} != current {expected_sig!r}"
                )
            return existing
        if not args.resume:
            raise FileExistsError(f"refusing to overwrite pre-existing cell without --resume: {cell_dir}")

    status_path.unlink(missing_ok=True)
    batch_path = case.batch_for(model_name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-model", model_name,
        "--arms", arm_name,
        "--worker-arm", arm_name,
        "--worker-case", case.name,
        "--worker-pdb-id", case.pdb_id or "",
        "--worker-tokens", str(case.tokens),
        "--worker-batch", "" if batch_path is None else str(batch_path),
        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir", str(cell_dir),
        "--release", args.release,
        "--recycles", str(wl["recycles"]),
        "--steps", str(wl["steps"]),
        "--samples", str(wl["samples"]),
        "--band-rows", str(args.band_rows),
        "--trimul-band", str(args.trimul_band),
        "--warmup", str(args.warmup),
        "--repeats", str(args.repeats),
        "--worker-seed", str(seed),
        "--device", args.device,
        "--backend", arm_backend,
        "--r-cut", str(args.r_cut),
        "--sigma-cut", str(args.sigma_cut),
        "--tier-int4-frac", str(args.tier_int4_frac),
        "--tier-u2-3d-frac", str(args.tier_u2_3d_frac),
    ]
    if args.synthetic:
        cmd.append("--synthetic")
        cmd.extend(["--tokens", str(case.tokens)])
    else:
        cmd.extend(["--prepared-dir", str(args.prepared_dir)])
    if args.weights is not None:
        cmd.extend(["--weights", str(args.weights)])
    if args.res_keep_frac is not None:
        cmd.extend(["--res-keep-frac", str(args.res_keep_frac)])
    if args.no_write_structures:
        cmd.append("--no-write-structures")
    if args.no_comm_events:
        cmd.append("--no-comm-events")
    if getattr(args, "trace_timeline", False):
        cmd.append("--trace-timeline")
        cmd.extend(["--trace-interval-s", str(getattr(args, "trace_interval_s", 0.1))])

    timeout_s = None if args.cell_timeout_s <= 0 else float(args.cell_timeout_s)
    stdout_log = cell_dir / "stdout.log"
    stderr_log = cell_dir / "stderr.log"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
        stdout_log.write_text(proc.stdout or "", encoding="utf-8")
        stderr_log.write_text(proc.stderr or "", encoding="utf-8")
    except subprocess.TimeoutExpired as exc:
        out_txt = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_txt = exc.stderr.decode() if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        stdout_log.write_text(out_txt, encoding="utf-8")
        stderr_log.write_text(err_txt, encoding="utf-8")
        fline = _first_line(err_txt) or f"cell timed out after {timeout_s}s"
        _write_json_atomic(
            status_path,
            {
                "schema_version": SCHEMA_VERSION,
                "status": "timeout",
                "failure_class": "timeout",
                "first_error_line": fline,
                "tokens": case.tokens,
                "config_signature": expected_sig,
                "record_path": str(record_path),
            },
        )
        return json.loads(status_path.read_text(encoding="utf-8"))

    if status_path.is_file():
        return json.loads(status_path.read_text(encoding="utf-8"))

    combined = f"{proc.stderr or ''}\n{proc.stdout or ''}"
    fclass, fline = classify_failure(combined, returncode=proc.returncode)
    status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
    _write_json_atomic(
        status_path,
        {
            "schema_version": SCHEMA_VERSION,
            "status": status,
            "failure_class": fclass,
            "first_error_line": fline,
            "tokens": case.tokens,
            "config_signature": expected_sig,
            "record_path": str(record_path),
        },
    )
    return json.loads(status_path.read_text(encoding="utf-8"))


def _write_skipped_after_oom(
    *,
    cell_dir: Path,
    model_name: str,
    arm_name: str,
    case: CaseSpec,
    seed: int,
    oom_case: str,
    args,
) -> None:
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    if getattr(args, "resume", False) and status_path.is_file() and record_path.is_file():
        existing = json.loads(status_path.read_text(encoding="utf-8"))
        if existing.get("status") == "fit":
            return
    wl = _effective_workload(args, model_name)
    arm_spec = e2e_driver.ARM_SPECS.get(arm_name)
    arm_backend = (
        e2e_driver._resolve_arm_backend(args.backend, arm_spec, torch.device(args.device))
        if arm_spec is not None
        else args.backend
    )
    program_name = (
        f"virtualfold-{arm_name}"
        if (arm_spec is not None and arm_spec.virtualfold)
        else (f"resfold-{arm_name}" if arm_name != "control_bf16" else "streamfold-control-bf16")
    )
    _write_json_atomic(
        record_path,
        {
            "schema_version": SCHEMA_VERSION,
            "program": program_name,
            "resfold_commit": e2e_driver._git_commit(),
            "model": model_name,
            "arm": arm_name,
            "backend": arm_backend,
            "case": case.name,
            "pdb_id": case.pdb_id,
            "tokens": case.tokens,
            "seed": int(seed),
        "rng_device": "cpu",
            "workload": {**wl, "warmup": int(args.warmup), "repeats": int(args.repeats)},
            "status": "skipped_after_oom",
            "failure_class": "skipped_after_oom",
            "first_error_line": f"skipped after GPU OOM on {oom_case}",
        },
    )
    _write_json_atomic(
        status_path,
        {
            "schema_version": SCHEMA_VERSION,
            "status": "skipped_after_oom",
            "failure_class": "skipped_after_oom",
            "first_error_line": f"skipped after GPU OOM on {oom_case}",
            "tokens": case.tokens,
            "record_path": str(record_path),
        },
    )


# ------------------------------------------------------------------ Scoring & Summary Aggregation


def _score_and_aggregate(
    *,
    out_dir: Path,
    models: Sequence[str],
    arms: Sequence[str],
    cases: Sequence[CaseSpec],
    seeds: Sequence[int],
    usalign_bin: str,
    monlib_dir: Path | None,
    ceilings: Mapping[str, Any] | None = None,
    score_workers: int = 1,
    use_score_cache: bool = True,
    usalign_fast: bool = False,
) -> dict[str, Any]:
    if int(score_workers) < 1:
        raise ValueError(f"score_workers must be >= 1, got {score_workers}")

    usalign_available = bool(usalign_bin) and Path(usalign_bin).is_file()
    cell_entries: list[dict[str, Any]] = []
    score_tasks: list[dict[str, Any]] = []

    for model in models:
        for arm in arms:
            for case in cases:
                for seed in seeds:
                    cell_dir = out_dir / model / arm / case.name / f"seed-{seed}"
                    rec_path = cell_dir / "record.json"
                    st_path = cell_dir / "status.json"
                    if not rec_path.is_file() and not st_path.is_file():
                        continue
                    rec = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else {}
                    st = json.loads(st_path.read_text(encoding="utf-8")) if st_path.is_file() else {}
                    status = str(rec.get("status") or st.get("status") or "error")
                    cell_key = (model, arm, case.name, int(seed))
                    cell_entries.append({
                        "cell_key": cell_key,
                        "model": model,
                        "arm": arm,
                        "case": case,
                        "seed": int(seed),
                        "cell_dir": cell_dir,
                        "rec_path": rec_path,
                        "rec": rec,
                        "st": st,
                        "status": status,
                    })
                    struct_root_str = (rec.get("structures") or {}).get("structure_root")
                    if status == "fit" and struct_root_str:
                        ref_path = case.reference_cif or (
                            Path(rec["reference_cif"]) if rec.get("reference_cif") else None
                        )
                        top_sample = int((rec.get("structures") or {}).get("top_sample") or 0)
                        score_tasks.append({
                            "cell_key": cell_key,
                            "cell_dir": str(cell_dir),
                            "structure_root": str(struct_root_str),
                            "seed": int(seed),
                            "top_sample": top_sample,
                            "reference_cif": None if ref_path is None else str(ref_path),
                            "usalign_bin": str(usalign_bin),
                            "usalign_available": usalign_available,
                            "usalign_fast": bool(usalign_fast),
                            "monlib_dir": None if monlib_dir is None else str(monlib_dir),
                            "use_score_cache": bool(use_score_cache),
                        })

    def _log_progress(done: int, total: int, res: dict[str, Any]) -> None:
        m, a, cname, s = res["cell_key"]
        acc = res["acc_info"]
        tm_s = "—" if acc.get("tm_score") is None else f"{float(acc['tm_score']):.4f}"
        geom_s = str(acc.get("geometry_status") or "—")
        tag = "cached" if res.get("cached") else f"{float(res.get('elapsed_s') or 0.0):.1f}s"
        print(
            f"[score] {done}/{total} {m}/{a}/{cname}/seed-{s} ({tag}, tm={tm_s}, geom={geom_s})",
            flush=True,
        )

    scored_by_key = score_cells.score_cells_batch(
        score_tasks,
        score_workers=int(score_workers),
        on_complete=_log_progress if len(score_tasks) > 0 else None,
    )

    rows: list[dict[str, Any]] = []
    record_cache: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    coord_cache: dict[tuple[str, str, str, int], np.ndarray] = {}

    for entry in cell_entries:
        model = entry["model"]
        arm = entry["arm"]
        case = entry["case"]
        seed = entry["seed"]
        cell_dir = entry["cell_dir"]
        rec_path = entry["rec_path"]
        rec = entry["rec"]
        st = entry["st"]
        status = entry["status"]
        cell_key = entry["cell_key"]

        timing = rec.get("timing") or {}
        p_sec = rec.get("phase_seconds") or {}
        mem = rec.get("memory") or {}
        p_mem = rec.get("phase_memory") or {}
        wl = rec.get("workload") or {}
        comm = rec.get("communication") or {}
        c_ph = comm.get("by_phase") or {}
        c_tr = c_ph.get("trunk") or {}
        c_df = c_ph.get("diffusion") or {}
        diff_tel = rec.get("diffusion_telemetry") or {}
        active_tile_frac = comm.get("diffusion_active_tile_frac")
        if active_tile_frac is None and diff_tel.get("mean_active_tile_frac") is not None:
            active_tile_frac = float(diff_tel["mean_active_tile_frac"])

        scored = scored_by_key.get(cell_key)
        if scored is not None:
            for warn in scored.get("warnings") or ():
                print(warn, file=sys.stderr)
            acc_info = dict(scored["acc_info"])
        else:
            acc_info = score_cells.default_acc_info()

        tc_path = cell_dir / "top_coords.npz"
        if status == "fit" and tc_path.is_file():
            with np.load(tc_path) as arr:
                coord_cache[(model, arm, case.name, int(seed))] = np.asarray(arr["coords"], dtype=np.float32)

        row: dict[str, Any] = {
            "model": model,
            "arm": arm,
            "backend": rec.get("backend"),
            "case": case.name,
            "pdb_id": case.pdb_id or rec.get("pdb_id"),
            "tokens": int(rec.get("tokens") or st.get("tokens") or case.tokens),
            "seed": int(seed),
            "rng_device": "cpu",
            "status": status,
            "failure_class": rec.get("failure_class") or st.get("failure_class"),
            "first_error_line": rec.get("first_error_line") or st.get("first_error_line"),
            "gpu_name": rec.get("gpu_name") or st.get("gpu_name"),
            "gpu_total_gib": rec.get("gpu_total_gib"),
            "allocator": rec.get("allocator"),
            "memory_counter": rec.get("memory_counter"),
            "recycles": wl.get("recycles"),
            "steps": wl.get("steps"),
            "samples": wl.get("samples"),
            "warmup": wl.get("warmup"),
            "repeats": wl.get("repeats"),
            "cold_s": timing.get("cold_s"),
            "warm_median_s": timing.get("warm_median_s"),
            "warm_spread_pct": timing.get("warm_spread_pct"),
            "trunk_s": p_sec.get("trunk"),
            "diffusion_s": p_sec.get("diffusion"),
            "heads_s": p_sec.get("heads"),
            "peak_allocated_gib": mem.get("peak_allocated_gib"),
            "peak_reserved_gib": mem.get("peak_reserved_gib"),
            "trunk_peak_allocated_gib": (p_mem.get("trunk") or {}).get("peak_allocated_gib"),
            "diffusion_peak_allocated_gib": (p_mem.get("diffusion") or {}).get("peak_allocated_gib"),
            "heads_peak_allocated_gib": (p_mem.get("heads") or {}).get("peak_allocated_gib"),
            "host_peak_rss_gib": rec.get("host_peak_rss_gib"),
            "memory_plan": rec.get("memory_plan"),
            "resfold_commit": rec.get("resfold_commit"),
            "record_path": str(rec_path),
            **acc_info,
            "speedup_vs_control": None,
            "trunk_speedup_vs_control": None,
            "diffusion_speedup_vs_control": None,
            "tm_delta_vs_control": None,
            "lddt_delta_vs_control": None,
            "coord_rmsd_vs_control": None,
            "coord_max_abs_vs_control": None,
            "comm_h2d_gib": comm.get("h2d_gib"),
            "comm_d2h_gib": comm.get("d2h_gib"),
            "comm_total_gib": comm.get("total_gib"),
            "comm_h2d_gib_per_s": comm.get("h2d_gib_per_s"),
            "comm_d2h_gib_per_s": comm.get("d2h_gib_per_s"),
            "comm_copy_s": comm.get("copy_s"),
            "comm_stall_s": comm.get("stall_s"),
            "comm_exposed_wait_s": comm.get("exposed_wait_s"),
            "comm_wait_pct": comm.get("wait_pct_of_wall"),
            "comm_overlap_pct": comm.get("overlap_pct"),
            "comm_quant_s": comm.get("quant_s"),
            "comm_cpu_pack_s": comm.get("cpu_pack_s"),
            "trunk_comm_h2d_gib": c_tr.get("h2d_gib"),
            "trunk_comm_wait_s": c_tr.get("exposed_wait_s"),
            "diffusion_comm_h2d_gib": c_df.get("h2d_gib"),
            "diffusion_comm_wait_s": c_df.get("exposed_wait_s"),
            "diffusion_active_tile_frac": active_tile_frac,
            "comm_traffic_reduction_vs_control": None,
        }
        rows.append(row)
        record_cache[(model, arm, case.name, int(seed))] = row

    # Paired comparison against control_bf16 on the exact same (model, case, seed, gpu_name) and matching timing scope.
    for row in rows:
        if row["arm"] == "control_bf16" or row["status"] != "fit":
            continue
        ctrl = record_cache.get((row["model"], "control_bf16", row["case"], int(row["seed"])))
        if ctrl is None or ctrl["status"] != "fit":
            continue
        if ctrl.get("gpu_name") != row.get("gpu_name"):
            continue
        if bool(ctrl.get("warmup")) == bool(row.get("warmup")):
            c_t = ctrl["warm_median_s"] if row.get("warmup") else ctrl["cold_s"]
            a_t = row["warm_median_s"] if row.get("warmup") else row["cold_s"]
            if c_t and a_t and float(a_t) > 0:
                row["speedup_vs_control"] = round(float(c_t) / float(a_t), 4)
            if ctrl.get("trunk_s") and row.get("trunk_s") and float(row["trunk_s"]) > 0:
                row["trunk_speedup_vs_control"] = round(float(ctrl["trunk_s"]) / float(row["trunk_s"]), 4)
            if ctrl.get("diffusion_s") and row.get("diffusion_s") and float(row["diffusion_s"]) > 0:
                row["diffusion_speedup_vs_control"] = round(float(ctrl["diffusion_s"]) / float(row["diffusion_s"]), 4)
        if ctrl.get("comm_total_gib") and row.get("comm_total_gib") and float(row["comm_total_gib"]) > 0:
            row["comm_traffic_reduction_vs_control"] = round(
                float(ctrl["comm_total_gib"]) / float(row["comm_total_gib"]), 4
            )
        if ctrl.get("tm_score") is not None and row.get("tm_score") is not None:
            row["tm_delta_vs_control"] = round(float(row["tm_score"]) - float(ctrl["tm_score"]), 5)
        if ctrl.get("lddt") is not None and row.get("lddt") is not None:
            row["lddt_delta_vs_control"] = round(float(row["lddt"]) - float(ctrl["lddt"]), 5)
        key_a = (row["model"], row["arm"], row["case"], int(row["seed"]))
        key_c = (row["model"], "control_bf16", row["case"], int(row["seed"]))
        if key_a in coord_cache and key_c in coord_cache:
            c_a = torch.from_numpy(coord_cache[key_a]).float()
            c_c = torch.from_numpy(coord_cache[key_c]).float()
            if c_a.shape == c_c.shape:
                drift = e2e_driver._drift_metrics(c_a, c_c, torch.ones(c_a.shape[:-1], dtype=torch.bool))
                row["coord_rmsd_vs_control"] = drift["rmsd"]
                row["coord_max_abs_vs_control"] = drift["max_abs_diff"]

    if ceilings is None:
        cpath = out_dir / "ceilings.json"
        ceilings = json.loads(cpath.read_text(encoding="utf-8")) if cpath.is_file() else {}

    summary_dir = out_dir / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary_json = summary_dir / "benchmark_summary.json"
    summary_csv = summary_dir / "benchmark_summary.csv"
    summary_md = summary_dir / "benchmark_summary.md"

    payload = {
        "schema_version": SCHEMA_VERSION,
        "resfold_commit": e2e_driver._git_commit(),
        "models": list(models),
        "arms": list(arms),
        "cases": [{"name": c.name, "pdb_id": c.pdb_id, "tokens": c.tokens} for c in cases],
        "seeds": [int(s) for s in seeds],
        "usalign_fast": bool(usalign_fast),
        "ceilings": ceilings,
        "rows": rows,
    }
    _write_json_atomic(summary_json, payload)

    with summary_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col) for col in CSV_COLUMNS})

    md_lines = _render_markdown(payload, summary_csv, summary_json)
    summary_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def _fmt_num(val: Any, fmt: str = ".2f") -> str:
    if val is None:
        return "—"
    return format(float(val), fmt)


def _render_markdown(payload: Mapping[str, Any], csv_path: Path, json_path: Path) -> list[str]:
    rows = payload["rows"]
    gpus = list(dict.fromkeys(str(r["gpu_name"]) for r in rows if r.get("gpu_name")))
    commits = list(dict.fromkeys(str(r["resfold_commit"]) for r in rows if r.get("resfold_commit")))
    lines = [
        "# ResFold Benchmark Summary",
        "",
        f"- **Commits:** `{', '.join(commits) if commits else payload.get('resfold_commit', 'unknown')}`",
        f"- **Hardware:** {', '.join(gpus) if gpus else 'CPU / synthetic'}",
        "- **Primary GPU memory counter:** `torch.cuda.max_memory_allocated` (per phase); secondary: `max_memory_reserved`.",
        "",
        "## Length Ceilings",
        "",
        "| Model | Arm | Seed | Largest fit | Smallest GPU OOM | Ceiling | Status |",
        "| --- | --- | ---: | --- | --- | --- | --- |",
    ]
    for key, c in sorted((payload.get("ceilings") or {}).items()):
        fit_s = f"`{c['largest_fit_case']}` ({c['largest_fit_tokens']})" if c.get("largest_fit_tokens") else "—"
        oom_s = f"`{c['smallest_gpu_oom_case']}` ({c['smallest_gpu_oom_tokens']})" if c.get("smallest_gpu_oom_tokens") else "—"
        if c.get("largest_fit_tokens") and c.get("smallest_gpu_oom_tokens"):
            br = f"`[{c['largest_fit_tokens']}, {c['smallest_gpu_oom_tokens']})`"
        elif c.get("largest_fit_tokens"):
            br = f"`>= {c['largest_fit_tokens']}`"
        elif c.get("smallest_gpu_oom_tokens"):
            br = f"`< {c['smallest_gpu_oom_tokens']}`"
        else:
            br = "—"
        st_s = c.get("bracket_status", "—")
        if c.get("unresolved_reason"):
            st_s = f"{st_s} ({c['unresolved_reason']})"
        lines.append(
            f"| `{c.get('model')}` | `{c.get('arm')}` | {c.get('seed')} | {fit_s} | {oom_s} | {br} | {st_s} |"
        )

    time_col = "Cold (s)" if all(r.get("warm_median_s") is None for r in rows) else "Warm (s)"
    lines.extend([
        "",
        "## Per-Case Results (Speed, Memory, Accuracy)",
        "",
        f"| Case (Tokens) | Model | Arm | Status | Alloc Peak (GiB) | Trunk / Diff (s) | {time_col} | Speedup vs ctrl | TM-score | CA lDDT | Clashes/Bond/Ang |",
        "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ])
    for r in rows:
        geom = (
            f"{r['clashes_top']}/{r['bond_outliers_top']}/{r['angle_outliers_top']}"
            if r.get("geometry_status") == "ok"
            else "—"
        )
        sp = f"{float(r['speedup_vs_control']):.2f}x" if r.get("speedup_vs_control") is not None else "—"
        td = f"{_fmt_num(r.get('trunk_s'), '.1f')} / {_fmt_num(r.get('diffusion_s'), '.1f')}"
        wt = _fmt_num(r.get("warm_median_s") if r.get("warm_median_s") is not None else r.get("cold_s"), ".1f")
        lines.append(
            "| "
            + " | ".join([
                f"`{r['case']}` ({r['tokens']})",
                f"`{r['model']}`",
                f"`{r['arm']}`",
                str(r["status"]),
                _fmt_num(r.get("peak_allocated_gib"), ".2f"),
                td,
                wt,
                sp,
                _fmt_num(r.get("tm_score"), ".4f"),
                _fmt_num(r.get("lddt"), ".4f"),
                geom,
            ])
            + " |"
        )
    lines.extend([
        "",
        "## Per-Case Communication (PCIe Traffic, Fetch Rate, Wait-for-Data)",
        "",
        "| Case (Tokens) | Model | Arm | H2D / D2H (GiB) | Traffic Cut vs ctrl | H2D Rate (GiB/s) | Exposed Wait (s) | Wait (% wall) | Overlap Hidden (%) | Diff Active Tiles (%) |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in rows:
        if r.get("comm_h2d_gib") is None and r.get("comm_d2h_gib") is None:
            hd_s = "—"
        else:
            hd_s = f"{_fmt_num(r.get('comm_h2d_gib'), '.3f')} / {_fmt_num(r.get('comm_d2h_gib'), '.3f')}"
        cut_s = (
            f"{float(r['comm_traffic_reduction_vs_control']):.2f}x"
            if r.get("comm_traffic_reduction_vs_control") is not None
            else "—"
        )
        tile_s = (
            f"{100.0 * float(r['diffusion_active_tile_frac']):.1f}"
            if r.get("diffusion_active_tile_frac") is not None
            else "—"
        )
        lines.append(
            "| "
            + " | ".join([
                f"`{r['case']}` ({r['tokens']})",
                f"`{r['model']}`",
                f"`{r['arm']}`",
                hd_s,
                cut_s,
                _fmt_num(r.get("comm_h2d_gib_per_s"), ".2f"),
                _fmt_num(r.get("comm_exposed_wait_s"), ".3f"),
                _fmt_num(r.get("comm_wait_pct"), ".2f"),
                _fmt_num(r.get("comm_overlap_pct"), ".1f"),
                tile_s,
            ])
            + " |"
        )
    lines.extend(["", f"- Summary CSV: `{csv_path}`", f"- Summary JSON: `{json_path}`", ""])
    return lines


# ------------------------------------------------------------------ CLI & Main


def _effective_workload(args, model_name: str) -> dict[str, int]:
    dflt = WORKLOAD_DEFAULTS[model_name]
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
    p.add_argument("--prepared-dir", type=Path, default=None, help="Root created by benchmarks/inputs/prepare_inputs.sh")
    p.add_argument("--cases", type=str, default=None, help="Comma-separated case names under --prepared-dir")
    p.add_argument(
        "--cases-file",
        type=Path,
        default=None,
        help="File listing case names under --prepared-dir (one per line or comma-separated; '#' comments ignored)",
    )
    p.add_argument("--synthetic", action="store_true", help="Generate deterministic synthetic inputs for --tokens")
    p.add_argument("--tokens", default=DEFAULT_TOKENS, help="Comma-separated synthetic token lengths")
    p.add_argument("--models", default="af3", help="Comma-separated models from af3,boltz2,openfold3")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS), help="Comma-separated arms")
    p.add_argument("--stage", default="all", choices=("fold", "score", "all"), help="Pipeline stage")
    p.add_argument(
        "--stop-after-oom",
        action="store_true",
        help="Skip larger cases for a (model, arm, seed) after the first GPU OOM",
    )
    p.add_argument("--seeds", default="1", help="Comma-separated integer seeds")
    p.add_argument("--weights", type=Path, default=None, help="Override checkpoint weights path")
    p.add_argument("--release", default=OF3_DEFAULT_RELEASE.name, choices=sorted(OF3_RELEASES))
    p.add_argument("--recycles", type=int, default=None, help="Override model-default recycles (af3=10, b2/of3=3)")
    p.add_argument("--steps", type=int, default=None, help="Override model-default diffusion steps (default 200)")
    p.add_argument("--samples", type=int, default=None, help="Override model-default diffusion samples (default 5)")
    p.add_argument("--warmup", type=int, default=0, choices=(0, 1), help="Untimed warm-up pass before timed repeats")
    p.add_argument("--repeats", type=int, default=1, help="Measured warm repeats (or single cold run if warmup=0)")
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--backend", default="auto", choices=("auto", "torch", "triton", "cute"))
    p.add_argument("--r-cut", type=float, default=DEFAULT_CONTACT_RADIUS)
    p.add_argument("--sigma-cut", type=float, default=DEFAULT_SIGMA_CUT)
    p.add_argument("--res-keep-frac", type=float, default=None)
    p.add_argument("--tier-int4-frac", type=float, default=DEFAULT_TIER_INT4_FRAC)
    p.add_argument("--tier-u2-3d-frac", type=float, default=DEFAULT_TIER_U2_3D_FRAC)
    p.add_argument("--cell-timeout-s", type=float, default=7200.0, help="Per-cell subprocess timeout seconds (0=none)")
    p.add_argument("--resume", action="store_true", help="Reuse verified fit cells matching current configuration")
    p.add_argument("--no-write-structures", action="store_true", help="Skip heavy-atom mmCIF export")
    p.add_argument(
        "--no-comm-events",
        action="store_true",
        help="Disable offload_events CUDA copy/stall telemetry collection",
    )
    p.add_argument(
        "--trace-timeline",
        action="store_true",
        help="Write opt-in macro memory/phase and micro stream-overlap timeline.json per cell",
    )
    p.add_argument(
        "--trace-interval-s",
        type=float,
        default=0.1,
        help="Host sampling period in seconds when --trace-timeline is enabled",
    )
    p.add_argument("--usalign", type=str, default=DEFAULT_USALIGN, help="Path to USalign executable")
    p.add_argument(
        "--usalign-fast",
        action="store_true",
        help="Pass -fast to US-align (opt-in heuristic alignment for large >=30-chain complexes)",
    )
    p.add_argument("--monlib", type=Path, default=None, help="Optional CCP4 monomer library for geometry checks")
    p.add_argument(
        "--score-workers",
        type=int,
        default=1,
        help="Parallel CPU worker processes for structure and geometry scoring",
    )
    p.add_argument(
        "--no-score-cache",
        action="store_true",
        help="Ignore existing per-cell score_cache.json and recompute scores",
    )
    p.add_argument("--out", type=Path, default=None, help="Output directory root")
    p.add_argument("--dry-run", action="store_true", help="Print planned cases and paths without running")
    # Internal isolated subprocess worker flags
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", choices=e2e_driver.MODELS, help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.worker:
        return _run_worker(args)

    if args.out is None:
        parser.error("--out is required")

    models = parse_csv_strings(args.models, flag_name="--models")
    for m in models:
        if m not in e2e_driver.MODELS:
            parser.error(f"unknown model {m!r}; valid: {e2e_driver.MODELS}")
    arm_specs = e2e_driver.parse_arms(args.arms)
    for m in models:
        for spec in arm_specs:
            e2e_driver._validate_model_arm(m, spec)
    dev = torch.device(args.device)
    arm_backends = {spec.name: e2e_driver._resolve_arm_backend(args.backend, spec, dev) for spec in arm_specs}
    unique_backends = tuple(dict.fromkeys(arm_backends.values()))
    if len(unique_backends) == 1:
        args.backend = unique_backends[0]
    arms = [spec.name for spec in arm_specs]
    seeds = parse_csv_nonneg_ints(args.seeds, flag_name="--seeds")
    cases_filter = parse_csv_strings(args.cases, flag_name="--cases") if args.cases else []
    if args.cases_file is not None:
        for cname in parse_cases_file(args.cases_file):
            if cname not in cases_filter:
                cases_filter.append(cname)
    syn_tokens = parse_csv_tokens(args.tokens) if args.synthetic else []
    cases = discover_cases(
        prepared_dir=args.prepared_dir,
        cases_filter=cases_filter,
        synthetic=args.synthetic,
        tokens=syn_tokens,
    )
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    if args.score_workers < 1:
        parser.error("--score-workers must be >= 1")
    if not args.warmup and args.repeats > 1:
        parser.error("--repeats > 1 requires --warmup 1 (cold timing runs once)")

    if args.dry_run:
        preview = {
            "stage": args.stage,
            "models": models,
            "arms": arms,
            "seeds": seeds,
            "backend": args.backend,
            "device": args.device,
            "usalign_fast": bool(args.usalign_fast),
            "cases": [{"name": c.name, "pdb_id": c.pdb_id, "tokens": c.tokens} for c in cases],
            "out": str(args.out),
        }
        print(json.dumps(preview, indent=2, sort_keys=True))
        return 0

    ceilings_path = args.out / "ceilings.json"
    ceilings: dict[str, Any] = (
        json.loads(ceilings_path.read_text(encoding="utf-8")) if ceilings_path.is_file() else {}
    )
    if args.stage in ("fold", "all"):
        args.out.mkdir(parents=True, exist_ok=True)
        for model in models:
            for arm in arms:
                for seed in seeds:
                    key = f"{model}:{arm}:seed-{seed}"

                    def _probe(idx: int, _m=model, _a=arm, _s=seed) -> str:
                        c = cases[idx]
                        st = _run_cell_subprocess(
                            args=args,
                            model_name=_m,
                            arm_name=_a,
                            case=c,
                            seed=_s,
                            cell_dir=args.out / _m / _a / c.name / f"seed-{_s}",
                        )
                        return str(st.get("status") or "error")

                    def _skip(idx: int, oom_case: str, _m=model, _a=arm, _s=seed) -> None:
                        c = cases[idx]
                        _write_skipped_after_oom(
                            cell_dir=args.out / _m / _a / c.name / f"seed-{_s}",
                            model_name=_m,
                            arm_name=_a,
                            case=c,
                            seed=_s,
                            oom_case=oom_case,
                            args=args,
                        )

                    res = run_case_sweep(
                        cases,
                        _probe,
                        stop_after_oom=bool(args.stop_after_oom),
                        on_skip=_skip,
                    )
                    ceilings[key] = {"model": model, "arm": arm, "seed": seed, **res}
                    _write_json_atomic(ceilings_path, ceilings)

    if args.stage in ("score", "all"):
        payload = _score_and_aggregate(
            out_dir=args.out,
            models=models,
            arms=arms,
            cases=cases,
            seeds=seeds,
            usalign_bin=args.usalign,
            monlib_dir=args.monlib,
            ceilings=ceilings or None,
            score_workers=args.score_workers,
            use_score_cache=not args.no_score_cache,
            usalign_fast=bool(args.usalign_fast),
        )
        print(
            f"resfold bench summary: {len(payload['rows'])} cell(s) -> {args.out / 'summary' / 'benchmark_summary.json'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
