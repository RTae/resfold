#!/usr/bin/env python3
"""Native OpenFold3 v0.5.0 with the OpenBind checkpoint: the CPU key check of its install (upstream OpenFold3,
Apache 2.0).

    release.py --key-check --checkpoint P --cache-root C     # on the CPU, after benchmarks/programs/openfold3/install_release.sh

It checks the environment's clone of OpenFold3 (the commit of the openfold3 submodule, which the tag v0.5.0 names, with
no change), the installed version 0.5.0, and the checkpoint's name, size and SHA-256. Then it builds the 0.5.0 model on
the CPU, without DeepSpeed, cuEquivariance or Triton, and loads the checkpoint as the native inference setup does
(benchmarks-models/openfold3/openfold3/entry_points/experiment_runner.py:161-163, benchmarks-models/openfold3/openfold3/core/utils/
checkpoint_loading_utils.py:44-80). It compares the keys and shapes as tools/openfold3_reference/p2.py:92-102 does for
0.4.3.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
# Direct execution adds this directory first. Only the repository's own packages may come from the checkout.
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.openfold3_reference.p2 import _git, compare_keys, local_folders, shapes_of  # noqa: E402
from tools.tier2_reference.sources import MODEL_SOURCES  # noqa: E402

SOURCE = MODEL_SOURCES["openfold3"]
COMMIT = "c4771653c5d0a3ebb0b3af71b05efd64bc44ee86"     # the gitlink of the openfold3 submodule
VERSION = "0.5.0"                                        # setuptools-scm drops the tag's "v"
# of3-ob-2025-06-30-174k.pt on fuse, as the .sha256 file beside it records it (downloaded on 2026-09-28)
CHECKPOINT_SHA256 = "bd43301c011d5f87580d3e8b548658869433e4488399feb03035ba248f8e29e4"
CHECKPOINT_BYTES = 2_287_872_989


def checkpoint_identity(path: str | Path) -> dict[str, Any]:
    """The OpenBind checkpoint by its name, size and SHA-256, before any OpenFold3 import."""
    path = Path(path)
    if path.name != SOURCE["model"]:
        raise ValueError(f"The 0.5.0 key check reads {SOURCE['model']}, not {path.name}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {path}. Automatic downloads are disabled")
    if path.stat().st_size != CHECKPOINT_BYTES:
        raise ValueError(f"{path} holds {path.stat().st_size} bytes, not {CHECKPOINT_BYTES}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_SHA256:
        raise ValueError(f"The SHA-256 of {path} is {digest.hexdigest()}, not {CHECKPOINT_SHA256}")
    return {"path": str(path), "sha256": CHECKPOINT_SHA256, "bytes": CHECKPOINT_BYTES}


def clone_identity(prefix: str | Path | None = None) -> dict[str, Any]:
    """The environment's clone of OpenFold3: at the pinned commit, which the tag names, with no change."""
    clone = Path(prefix or sys.prefix) / "src" / "openfold-3"
    if not (clone / ".git").exists():
        raise FileNotFoundError(f"No clone of OpenFold3 {SOURCE['release']} at {clone}. "
                                "benchmarks/programs/openfold3/install_release.sh makes it")
    head = _git(clone, "rev-parse", "HEAD")
    if head != COMMIT or _git(clone, "rev-parse", f"{SOURCE['release']}^{{commit}}") != head:
        raise RuntimeError(f"{clone} is not OpenFold3 {SOURCE['release']} at {COMMIT}")
    if _git(clone, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{clone} holds modified files")
    return {"release": SOURCE["release"], "url": SOURCE["url"], "model": SOURCE["model"], "commit": COMMIT,
            "path": str(clone)}


def import_openfold3(source: dict[str, Any]) -> Any:
    """Import OpenFold3 from the clone, and refuse any other copy.

    A job checkout holds the openfold3 submodule's folder empty. As a namespace package it would win the import over
    the editable install, as tools/openfold3_reference/p2.py:127-144 explains. So the clone goes first on the path.
    """
    loaded = sys.modules.get("openfold3")
    if loaded is not None and getattr(loaded, "__file__", None) is None:
        raise RuntimeError(f"openfold3 was imported as a namespace package from {list(loaded.__path__)}")
    if source["path"] not in sys.path:
        sys.path.insert(0, source["path"])
    import openfold3

    origin = getattr(openfold3, "__file__", None)
    if origin is None or not Path(origin).resolve().is_relative_to(Path(source["path"]).resolve()):
        raise RuntimeError(f"OpenFold3 imported outside its pinned {SOURCE['release']} clone: {origin}")
    installed = importlib.metadata.version("openfold3")
    if installed != VERSION:
        raise RuntimeError(f"The installed OpenFold3 is {installed}, not {VERSION}")
    return openfold3


def cpu_settings() -> dict[str, Any]:
    """The runner YAML of the key check: the predict preset on the CPU, with every accelerated kernel off.

    The kernels' switches are those of the eval memory settings (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/
    config/model_config.py:114-119). None of them changes the model's parameters.
    """
    return {
        "experiment_settings": {"mode": "predict", "use_msa_server": False, "use_templates": False},
        "model_update": {"presets": ["predict"], "custom": {
            "settings": {"memory": {"eval": {"use_cueq_triangle_kernels": False,
                                             "use_deepspeed_evo_attention": False,
                                             "use_triton_triangle_kernels": False}}}}},
        "data_module_args": {"num_workers": 0},
        "pl_trainer_args": {"accelerator": "cpu", "devices": 1, "precision": "32-true"},
    }


def key_check(checkpoint: str | Path, cache_root: str | Path) -> dict[str, Any]:
    """Build the 0.5.0 model on the CPU and compare the OpenBind checkpoint's keys and shapes with it."""
    asset = checkpoint_identity(checkpoint)
    folders = local_folders(cache_root)   # OPENFOLD_CACHE and TMPDIR under the cache, never under /home
    source = clone_identity()
    openfold3 = import_openfold3(source)
    from openfold3.core.utils.checkpoint_loading_utils import get_state_dict_from_checkpoint, load_checkpoint
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
    from openfold3.entry_points.validator import InferenceExperimentConfig

    output = Path(folders["TMPDIR"]) / "key_check"
    config = InferenceExperimentConfig(inference_ckpt_path=Path(asset["path"]), **cpu_settings())
    model = InferenceExperimentRunner(config, None, None, False, False, output).lightning_module
    raw = load_checkpoint(Path(asset["path"]))
    form = ("flat" if "module" not in raw and "state_dict" not in raw
            else "ema.params" if "ema" in raw else "module or state_dict")
    state_dict, _ = get_state_dict_from_checkpoint(raw, init_from_ema_weights=True)
    keys = compare_keys(shapes_of(model.state_dict()), shapes_of(state_dict))
    return dict(status="ok" if keys["ok"] else "mismatch", checkpoint_keys=keys, checkpoint_form=form,
                top_level_type=type(raw).__name__, source=source, openfold3_file=openfold3.__file__, asset=asset,
                version=importlib.metadata.version("openfold3"))


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="the CPU key check of the OpenFold3 v0.5.0 install")
    parser.add_argument("--key-check", action="store_true", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    result = key_check(args.checkpoint, args.cache_root)
    print(json.dumps(result, indent=2, default=str))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
