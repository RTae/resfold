"""Fail-closed MegaFold qualification without native imports or asset downloads.

The upstream CLI loads a local checkpoint (benchmarks-models/megafold/megafold/cli.py:328-350).
No publisher-authorized compatible trained asset is qualified for this integration.
Trained inference stays blocked. Tier 2 runs seeded random weights for length, memory and time only (adapter.py).
"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

PIN = "845905e7c707cf4004404354156df97f2efc4fde"
UPSTREAM = "https://github.com/Supercomputing-System-AI-Lab/MegaFold.git"
LICENSE_SHA256 = "c9b415b53a6ca475be0ed8042d9bc7e4e6279ce186cc695ee79bafa74db29976"
CACHE_KEYS = ("TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR", "XDG_CACHE_HOME", "UV_CACHE_DIR", "MPLCONFIGDIR")
REPO = Path(__file__).resolve().parents[2]


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], check=True, capture_output=True, text=True, timeout=30,
    ).stdout.strip()


def source_identity(repo: Path) -> dict:
    """Verify the commit-pinned Gitlink and the stored origin URL, which no url.<base>.insteadOf rule rewrites."""
    source = repo / "benchmarks-models/megafold"
    if not (source / ".git").exists():
        raise ValueError("The pinned MegaFold submodule is not initialized.")
    if _git(repo, "ls-files", "--stage", "--", "benchmarks-models/megafold") != f"160000 {PIN} 0\tbenchmarks-models/megafold":
        raise ValueError("The MegaFold Gitlink differs from the qualified source pin.")
    if _git(source, "rev-parse", "HEAD") != PIN:
        raise ValueError("The MegaFold checkout differs from its Gitlink.")
    if _git(source, "config", "--get", "remote.origin.url") != UPSTREAM:   # get-url would apply insteadOf
        raise ValueError("The MegaFold origin differs from the publisher repository.")
    if _git(source, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError("The MegaFold source contains changes or untracked files.")
    if hashlib.sha256((source / "LICENSE").read_bytes()).hexdigest() != LICENSE_SHA256:
        raise ValueError("The MegaFold license differs from the verified publisher license.")
    return {"path": str(source.resolve()), "commit": PIN, "url": UPSTREAM, "license": "MIT", "release": None}


def _cpu_policy_errors() -> list[str]:
    errors = []
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("NVIDIA_VISIBLE_DEVICES") != "none":
        errors.append("Set CUDA_VISIBLE_DEVICES='' and NVIDIA_VISIBLE_DEVICES=none before CPU preflight.")
    from tools.datapath import check_data_path

    for key in CACHE_KEYS:
        try:
            check_data_path(os.environ.get(key, ""), key)
        except ValueError:
            errors.append(f"Set {key} to an absolute cache path outside /home, or under SF_DATA, before CPU preflight.")
    return errors


def preflight(repo: Path = REPO, checkpoint: Path | None = None) -> dict:
    """Report source readiness separately from the always-blocked trained predictor."""
    result = {
        "status": "blocked", "scope": "CPU source and prerequisite checks only",
        "cpu_source_ready": False, "predictor_ready": False, "matched_trained_asset": False,
        "native_environment_qualified": False, "native_imported": False,
        "native_gpu_qualified": False, "completed_measurements": 0, "accepted_results": 0,
        "downloads": False, "checkpoint_deserialized": False, "source": None,
        "blockers": _cpu_policy_errors(),
        "checkpoint_candidate": {"provided": checkpoint is not None, "is_file": None, "qualified": False},
    }
    if result["blockers"]:
        return result
    try:
        result["source"] = source_identity(Path(repo))
        result["cpu_source_ready"] = True
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        result["blockers"].append(f"Source qualification failed: {exc}")
    if checkpoint is not None:
        # A path, hash, or plausible package schema does not prove publisher rights or trained provenance.
        result["checkpoint_candidate"]["is_file"] = Path(checkpoint).is_file()
    result["blockers"].extend([
        "No publisher-authorized compatible trained MegaFold checkpoint is qualified. Do not predict for accuracy.",
        "Native checkpoint loading remains unqualified. Tier 2 measures seeded random weights for length, memory and time only (owner, 2026-10-07). Do not use AF3 conversion.",
    ])
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only MegaFold preflight. The trained predictor remains blocked.")
    parser.add_argument("--repo", type=Path, default=REPO, help="Repository with the pinned MegaFold Gitlink")
    parser.add_argument("--checkpoint", type=Path, help="Local candidate path only. Never opened, loaded, downloaded, or qualified.")
    args = parser.parse_args(argv)
    print(json.dumps(preflight(args.repo, args.checkpoint), indent=2))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
