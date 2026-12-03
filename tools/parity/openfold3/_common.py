"""The setup that the native OpenFold3 parity dumps of this folder share (upstream OpenFold3, Apache 2.0).

Each script runs one native OpenFold3 release with its checkpoint on the CPU in float32, with every accelerated
kernel off, and writes the ``.npz`` files that the StreamFold port's parity tests read. ``--release`` selects it:

- ``0.4.3`` (the default): release 0.4.3 at the commit that BioIR pins, with the preview2 checkpoint of3-p2-155k.pt,
  the model that the port follows. Its environment is the native OpenFold3 control of Tier 2
  (benchmarks/programs/openfold3/install_p2.sh).
- ``0.5.0``: release v0.5.0, the commit of the openfold3 submodule, with the OpenBind checkpoint, in the environment
  that benchmarks/programs/openfold3/install_release.sh builds.

The scripts run on fuse0 in the selected release's environment, from a checkout of this repository at a pushed
commit. ``preflight.py`` checks a release without a dump::

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/<group>.py \
        [--release 0.4.3|0.5.0] [case ...]

Run order: ``batch.py`` first, because ``trunk.py``, ``diffusion.py``, ``heads.py`` and ``model.py`` read its
batches. ``ops.py`` reads no batch. With no case a script runs every case of its group.

Environment variables, each over the selected release's default:

- ``STREAMFOLD_OF3_WEIGHTS``: the checkpoint. Its name, size and SHA-256 must still be the release's.
- ``STREAMFOLD_OF3_REFERENCE_DIR``: the root that the scripts read the batches from.
- ``STREAMFOLD_OF3_REFERENCE_OUT``: the root that the scripts write to, default the reading root.
- ``OF3_PARITY_CCD``: Biotite's chemical component file that the batches pin.
- ``OF3_PARITY_CACHE``: OpenFold3's cache and temporary folders, never under /home.
- ``OF3_PARITY_ENV``: the release's environment, which ``check_environment`` compares with the running Python.

A script writes ``<write root>/<group>/<case>.npz`` and refuses to replace a file. Every file holds a JSON string
``meta`` beside its arrays. It names the release, the native commit, the checkpoint's SHA-256, the SHA-256 of the
inputs, the resolved settings and this repository's commit (``savez`` refuses a file without them). A reader refuses a
dump of another commit or checkpoint. The outputs derive from the checkpoint and stay on fuse. Never commit them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import inspect
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.datapath import check_data_path  # noqa: E402
from tools.hashing import sha256  # noqa: E402

OPENFOLD3_P2_SHA256 = {
    "checkpoint": "af09eac4f29cef856633af07558cb143226fe95ebbef2c20921769d4a5f4bee4",
    "ccd": "473d845c8b250b188dbed9bf505ae206692a178a2a7c4869bf8f9de707ffcc0c",
}
OF3_P2_RELEASE = {"release": "0.4.3", "commit": "0bb17be5199846e806b6347b6e17c6249c88ff1b", "model": "of3-p2-155k.pt"}
OF3_050_RELEASE = {
    "release": "v0.5.0",
    "version": "0.5.0",
    "commit": "c4771653c5d0a3ebb0b3af71b05efd64bc44ee86",
    "model": "of3-ob-2025-06-30-174k.pt",
    "checkpoint_sha256": "bd43301c011d5f87580d3e8b548658869433e4488399feb03035ba248f8e29e4",
    "checkpoint_bytes": 2_287_872_989,
}
VERSION_TENSOR = "model.version_tensor"

FUSE = Path("/mnt/fuse4_data/tae")
CCD = Path(os.environ.get("OF3_PARITY_CCD", FUSE / "weights/bench_v2/openfold3/components.bcif"))
THREADS = 8     # the login node's share (plan section 3.2)
KERNEL_FLAGS = ("use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma")


@dataclass(frozen=True)
class Release:
    """A native OpenFold3 release: where it lives on fuse, its checkpoint, and how its API differs.

    ``single_attention`` and ``rollout`` are the attention keywords that the native parents pass: the pairformer to its
    single attention, and the rollout to the sampler, which hands them on to the denoiser.
    """

    name: str                       # the value of --release
    tag: str                        # the tag that names the commit in the environment's clone
    version: str                    # the installed package's version
    commit: str
    env: Path
    checkpoint: Path
    checkpoint_sha256: str
    checkpoint_bytes: int
    reference_dir: Path
    cache: Path
    load_state_dict: str            # the runner's method that loads the checkpoint
    tf32_option: bool               # whether `run_openfold predict` takes --use_tf32
    transpose_bias: bool            # whether TriangleAttention takes transpose_bias
    single_attention: dict[str, Any]
    rollout: dict[str, Any]
    autocast_from_input: bool       # the forward's autocast reads the device of its input, or names "cuda"


OFF_FLAGS = dict.fromkeys(KERNEL_FLAGS, False)
RELEASES = {
    # 0.4.3: the checkpoint loads through benchmarks-models/bioir/3rdparty/openfold-3/openfold3/entry_points/experiment_runner.py:683-708.
    # Its predict command has no --use_tf32 and sets float32 products to "high" (run_openfold.py:155-167 there,
    # entry_points/import_utils.py:22-33 there). The ending-node triangle attention takes the transposed pair with no
    # transpose_bias (core/model/latent/base_blocks.py:387-408 there). The pairformer passes s=None and the kernel flags
    # to its single attention (core/model/latent/pairformer.py:193-202 there), the rollout the kernel flags to the
    # sampler, and both autocast on "cuda" (projects/of3_all_atom/model.py:384-406,418 there).
    "0.4.3": Release(
        name="0.4.3", tag=OF3_P2_RELEASE["release"], version="0.4.3",
        commit=OF3_P2_RELEASE["commit"], env=FUSE / "venvs/bench_v2/openfold3-p2-0.4.3",
        checkpoint=FUSE / "weights/bench_v2/openfold3" / OF3_P2_RELEASE["model"],
        checkpoint_sha256=OPENFOLD3_P2_SHA256["checkpoint"],
        checkpoint_bytes=2_287_928_196,     # of3-p2-155k.pt on fuse, whose SHA-256 the .sha256 file beside it records
        reference_dir=FUSE / "streamfold-reference-openfold3-p2", cache=FUSE / "cache/openfold3-parity-p2",
        load_state_dict="_warn_on_missing_version_tensor_in_load_statedict", tf32_option=False,
        transpose_bias=False, single_attention={"s": None, **OFF_FLAGS}, rollout=dict(OFF_FLAGS),
        autocast_from_input=False),
    # 0.5.0: benchmarks-models/openfold3/openfold3/entry_points/experiment_runner.py:750-784, benchmarks-models/openfold3/openfold3/run_openfold.py:175-190,
    # benchmarks-models/openfold3/openfold3/core/model/latent/base_blocks.py:397, benchmarks-models/openfold3/openfold3/core/model/latent/pairformer.py:195-200
    # and benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:386-407,420-422.
    "0.5.0": Release(
        name="0.5.0", tag=OF3_050_RELEASE["release"], version=OF3_050_RELEASE["version"],
        commit=OF3_050_RELEASE["commit"], env=FUSE / "venvs/bench_v2/openfold3-0.5.0",
        checkpoint=FUSE / "weights/bench_v2/openfold3" / OF3_050_RELEASE["model"],
        checkpoint_sha256=OF3_050_RELEASE["checkpoint_sha256"], checkpoint_bytes=OF3_050_RELEASE["checkpoint_bytes"],
        reference_dir=FUSE / "streamfold-reference-openfold3", cache=FUSE / "cache/openfold3-parity",
        load_state_dict="_load_state_dict_with_version_validation", tf32_option=True, transpose_bias=True,
        single_attention={"use_high_precision_attention": True}, rollout={"use_high_precision_attention": True},
        autocast_from_input=True),
}
DEFAULT_RELEASE = "0.4.3"       # owner decision 118: the port follows preview2


def select(name: str = DEFAULT_RELEASE) -> Release:
    """Make ``name`` the release of this process, with its paths or the environment's overrides."""
    global RELEASE, CHECKPOINT, REFERENCE_DIR, OUT_DIR, CACHE, ENV
    RELEASE = RELEASES[name]
    CHECKPOINT = Path(os.environ.get("STREAMFOLD_OF3_WEIGHTS", RELEASE.checkpoint))
    REFERENCE_DIR = Path(os.environ.get("STREAMFOLD_OF3_REFERENCE_DIR", RELEASE.reference_dir))
    OUT_DIR = Path(os.environ.get("STREAMFOLD_OF3_REFERENCE_OUT", REFERENCE_DIR))
    CACHE = Path(os.environ.get("OF3_PARITY_CACHE", RELEASE.cache))
    ENV = Path(os.environ.get("OF3_PARITY_ENV", RELEASE.env))
    return RELEASE


RELEASE: Release
CHECKPOINT: Path
REFERENCE_DIR: Path
OUT_DIR: Path
CACHE: Path
ENV: Path
select()

# Every accelerated or chunked path off. The predict preset sets chunk_size 1024
# (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/config/model_setting_presets.yml:10-18), and the eval settings turn the
# Triton triangle kernels on and share tune_chunk_size by a reference
# (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/config/model_config.py:53,114-127).
KERNELS_OFF = {"chunk_size": None, "tune_chunk_size": False, **OFF_FLAGS}
OFFLOAD_OFF = {"template_module": False, "msa_module": False, "confidence_heads": False, "token_cutoff": None}
REQUIRED_META = ("native_release", "native_commit", "checkpoint_sha256", "input_sha256", "settings", "tools_commit")
# The callers of the draws of an inference forward, in the same three files of both releases. In 0.5.0:
# benchmarks-models/openfold3/openfold3/core/model/feature_embedders/input_embedders.py:304,316,404,411,541,
# benchmarks-models/openfold3/openfold3/core/model/structure/diffusion_module.py:319,401 and
# benchmarks-models/openfold3/openfold3/core/model/structure/augmentation.py:35,61. Pocket sampling also draws
# (benchmarks-models/openfold3/openfold3/core/model/structure/diffusion_module.py:457,463), and batch.py refuses its inputs. In 0.4.3:
# benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/model/feature_embedders/input_embedders.py:298,310,398,405,535,
# core/model/structure/diffusion_module.py:331,347 and core/model/structure/augmentation.py:35,61 there.
DRAW_SITES = ("openfold3/core/model/feature_embedders/input_embedders.py",
              "openfold3/core/model/structure/diffusion_module.py",
              "openfold3/core/model/structure/augmentation.py")
DRAW_FUNCTIONS = ("randn", "randn_like", "rand", "randint", "randperm")


def runner_settings(recycles: int = 3, samples: int = 5, steps: int = 200, seed: int = 42) -> dict[str, Any]:
    """The runner YAML of every dump: the predict preset on the CPU in float32, every kernel and offload off."""
    return {
        "experiment_settings": {"mode": "predict", "seeds": [seed], "use_msa_server": False, "use_templates": False},
        "model_update": {"presets": ["predict"], "custom": {
            "settings": {"memory": {"eval": {**KERNELS_OFF, "offload_inference": dict(OFFLOAD_OFF)}}},
            "architecture": {"shared": {"num_recycles": recycles, "diffusion": {
                "no_full_rollout_samples": samples, "no_full_rollout_steps": steps}}}}},
        "data_module_args": {"num_workers": 0},     # in this process, so that the pin of the CCD file holds
        "pl_trainer_args": {"accelerator": "cpu", "devices": 1, "precision": "32-true"},
    }


def cpu_settings() -> int:
    """At most THREADS threads, float32 matrix products in full precision and TF32 off. Return the threads."""
    import torch

    threads = min(THREADS, int(os.environ.get("OMP_NUM_THREADS", THREADS)))
    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return threads


def check_resolved(model: Any) -> dict[str, Any]:
    """Refuse a model whose resolved eval settings or modules turn on a kernel, a chunk, a tuner or an offload."""
    memory = model.settings.memory.eval
    resolved = memory.to_dict()
    wrong = {key: resolved.get(key) for key, value in KERNELS_OFF.items() if resolved.get(key) != value}
    offload = resolved.get("offload_inference", {})
    wrong |= {f"offload_inference.{key}": offload.get(key) for key, value in OFFLOAD_OFF.items()
              if offload.get(key) != value}
    tuners = [name for name, module in model.named_modules() if getattr(module, "chunk_size_tuner", None) is not None]
    if wrong or tuners or model.training:
        raise RuntimeError(f"The native model is not in the parity settings: {wrong}, tuners in {tuners[:5]}, "
                           f"training {model.training}")
    return resolved


def output_root(root: str | Path | None = None) -> Path:
    """The writing root, outside /home or under SF_DATA, and outside this repository."""
    return check_data_path(Path(root or OUT_DIR).absolute(), "Parity dumps", {"the repository": REPO})


def to_numpy(value: Any, *, copy: bool = True) -> np.ndarray:
    import torch

    if value.dtype == torch.bfloat16:
        raise TypeError("The parity dumps hold float32 only, not bfloat16")
    arr = value.detach().to("cpu").numpy()
    return arr.copy() if copy else arr


def flatten(value: Any, prefix: str, arrays: dict[str, np.ndarray], extra: dict[str, Any],
            skip: tuple[str, ...] = (), *, copy: bool = True) -> None:
    """Put every tensor of a nested value into ``arrays`` under ``prefix/key``, and every other leaf into ``extra``."""
    import torch

    if torch.is_tensor(value):
        arrays[prefix] = to_numpy(value, copy=copy)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key in skip:
                extra[f"{prefix}/{key}" if prefix else str(key)] = "skipped"
            else:
                flatten(item, f"{prefix}/{key}" if prefix else str(key), arrays, extra, copy=copy)
    elif isinstance(value, (list, tuple)) and any(torch.is_tensor(item) or isinstance(item, (dict, list, tuple))
                                                  for item in value):
        for index, item in enumerate(value):
            flatten(item, f"{prefix}/{index}" if prefix else str(index), arrays, extra, copy=copy)
    else:
        plain = isinstance(value, (bool, int, float, str, type(None))) or (
            isinstance(value, list) and all(isinstance(v, (bool, int, float, str)) for v in value))
        extra[prefix] = value if plain else f"<{type(value).__name__}>"   # such as the batch's Biotite atom array


def unflatten(arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    """The nested dict of torch tensors that ``flatten`` wrote."""
    import torch

    tree: dict[str, Any] = {}
    for key, array in arrays.items():
        node = tree
        *parents, leaf = key.split("/")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = torch.from_numpy(np.array(array))
    return tree


def array_digest(arrays: dict[str, np.ndarray], files: tuple[str | Path, ...] = ()) -> str:
    """The SHA-256 of named arrays (sorted names, dtype, shape and bytes) and then of whole files."""
    digest = hashlib.sha256()
    for key in sorted(arrays):
        array = np.ascontiguousarray(arrays[key])
        digest.update(f"{key}|{array.dtype.str}|{array.shape}|".encode())
        digest.update(array.tobytes())
    for path in files:
        digest.update(f"file|{Path(path).name}|".encode())
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def savez(group: str, case: str, arrays: dict[str, np.ndarray], meta: dict[str, Any],
          root: str | Path | None = None) -> Path:
    """Write ``<root>/<group>/<case>.npz`` with ``meta`` as a JSON string. Refuse a file without its provenance."""
    missing = [key for key in REQUIRED_META if not meta.get(key)]
    if missing:
        raise ValueError(f"{group}/{case}: the dump lacks {', '.join(missing)}")
    bad = [key for key, value in arrays.items() if value.dtype.kind == "f" and not np.isfinite(value).all()]
    if bad:
        raise ValueError(f"{group}/{case}: non-finite values in {bad[:5]}")
    directory = output_root(root) / group
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{case}.npz"
    if path.exists():
        raise FileExistsError(f"{path} exists. A dump never replaces another")
    partial = directory / f".{case}.partial.npz"
    text = json.dumps({**meta, "group": group, "case": case}, sort_keys=True, default=str)
    # Compressed: the empty template features of a long batch are mostly zeros and would fill hundreds of MB
    np.savez_compressed(partial, meta=np.array(text), **arrays)
    os.replace(partial, path)
    print(f"wrote {path} ({len(arrays)} arrays)", flush=True)
    return path


def load(group: str, case: str, root: str | Path | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The arrays and the meta of a stored dump under the reading root. Refuse a dump of another release."""
    path = Path(root or REFERENCE_DIR) / group / f"{case}.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files if key != "meta"}
        meta = json.loads(str(data["meta"]))
    stored = (meta.get("native_commit"), meta.get("checkpoint_sha256"))
    if stored != (RELEASE.commit, RELEASE.checkpoint_sha256):
        raise RuntimeError(f"{path} holds native commit {stored[0]} with checkpoint {stored[1]}, not release "
                           f"{RELEASE.name} at {RELEASE.commit} with {RELEASE.checkpoint_sha256}")
    return arrays, meta


def load_batch(case: str, root: str | Path | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """A batch of batch.py as the native forward received it: tensors, then its other fields."""
    arrays, meta = load("batch", case, root)
    batch = unflatten(arrays)
    batch.update(meta["batch_fields"])
    return batch, meta


def tools_identity() -> dict[str, Any]:
    """This repository's commit. Refuse a checkout with changes, as a dump must name the code that made it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout
    changed = git("status", "--porcelain", "--untracked-files=no").strip()
    if changed:
        raise RuntimeError(f"The checkout {REPO} holds changes, so no commit names this dump:\n{changed}")
    return {"tools_commit": git("rev-parse", "HEAD").strip(), "tools_path": str(REPO)}


def check_environment(release: Release | None = None, prefix: str | Path | None = None) -> Path:
    """Refuse a Python of another environment than the release's own: ``OF3_PARITY_ENV`` for this process's release."""
    release = release or RELEASE
    env = ENV if release is RELEASE else release.env
    prefix = Path(prefix or sys.prefix)
    if prefix.resolve() != env.resolve():
        raise RuntimeError(f"Release {release.name} runs in {env}, not in {prefix}. "
                           f"OF3_PARITY_ENV names another environment of the release")
    return prefix


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def local_folders(cache_root: str | Path) -> dict[str, str]:
    """OpenFold3's cache and temporary folders under the run cache, never under /home."""
    root = Path(cache_root)
    folders = {"OPENFOLD_CACHE": root / "openfold3", "TMPDIR": root / "tmp"}
    for path in folders.values():
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({key: str(path) for key, path in folders.items()})
    tempfile.tempdir = None
    return {key: str(path) for key, path in folders.items()}


def shapes_of(state_dict: dict[str, Any]) -> dict[str, tuple]:
    return {key: tuple(getattr(value, "shape", ())) for key, value in state_dict.items()}


def compare_keys(model: dict[str, tuple], checkpoint: dict[str, tuple]) -> dict[str, Any]:
    """Require checkpoint keys and shapes to match the model (allowing only ``model.version_tensor`` missing)."""
    missing = sorted(set(model) - set(checkpoint))
    extra = sorted(set(checkpoint) - set(model))
    shapes = sorted(key for key in set(model) & set(checkpoint) if tuple(model[key]) != tuple(checkpoint[key]))
    return dict(ok=set(missing) <= {VERSION_TENSOR} and not extra and not shapes, model_keys=len(model),
                checkpoint_keys=len(checkpoint), missing=missing[:20], extra=extra[:20], shape_mismatch=shapes[:20])


def import_openfold3(source: dict[str, Any]) -> Any:
    """Import OpenFold3 from its pinned clone, refusing namespace packages."""
    loaded = sys.modules.get("openfold3")
    if loaded is not None and getattr(loaded, "__file__", None) is None:
        raise RuntimeError(f"openfold3 was imported as a namespace package from {list(loaded.__path__)}")
    if source["path"] not in sys.path:
        sys.path.insert(0, source["path"])
    import openfold3

    origin = getattr(openfold3, "__file__", None)
    if origin is None or not Path(origin).resolve().is_relative_to(Path(source["path"]).resolve()):
        raise RuntimeError(f"OpenFold3 imported outside its pinned clone: {origin}")
    return openfold3


def snapshot(value: Any, devices: dict, key: tuple = (), *, copy: bool = True) -> Any:
    """Return a CPU view or copy of tensors in ``value`` while recording original devices."""
    import torch

    if torch.is_tensor(value):
        devices[key] = value.device
        return value.detach().to("cpu", copy=copy)
    if isinstance(value, dict):
        return {k: snapshot(v, devices, (*key, k), copy=copy) for k, v in value.items()}
    if isinstance(value, list):
        return [snapshot(v, devices, (*key, i), copy=copy) for i, v in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(snapshot(v, devices, (*key, i), copy=copy) for i, v in enumerate(value))
    return value


def ccd_in_use() -> dict[str, Any]:
    """Return the active Biotite chemical component file path and SHA-256."""
    from biotite.structure.info import ccd

    path = Path(ccd._CCD_FILE).resolve()
    return {"path": str(path), "sha256": sha256(path) if path.is_file() else None}


def pin_ccd(path: str | Path) -> dict[str, Any]:
    """Point Biotite at ``path`` before any residue is read and return ``ccd_in_use()``."""
    import biotite.structure.info as info

    info.set_ccd_path(Path(path))
    return ccd_in_use()


def clone_identity(release: Release | None = None, prefix: str | Path | None = None) -> dict[str, Any]:
    """The environment's clone of OpenFold3: at the release's commit, which its tag names, with no change."""
    release = release or RELEASE
    clone = Path(prefix or sys.prefix) / "src" / "openfold-3"
    if not (clone / ".git").exists():
        raise FileNotFoundError(f"No clone of OpenFold3 {release.tag} at {clone}")
    head = _git(clone, "rev-parse", "HEAD")
    if head != release.commit or _git(clone, "rev-parse", f"{release.tag}^{{commit}}") != head:
        raise RuntimeError(f"{clone} is not OpenFold3 {release.tag} at {release.commit}")
    if _git(clone, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{clone} holds modified files")
    return {"release": release.name, "tag": release.tag, "commit": head, "path": str(clone)}


def import_native(release: Release | None = None) -> tuple[dict[str, Any], Any]:
    """The clone's identity, and OpenFold3 imported from that clone at the release's installed version."""
    release = release or RELEASE
    check_environment(release)
    source = clone_identity(release)
    openfold3 = import_openfold3(source)    # the clone first on the path, never the submodule's empty folder
    installed = importlib.metadata.version("openfold3")
    if installed != release.version:
        raise RuntimeError(f"The installed OpenFold3 is {installed}, not {release.version}")
    return source, openfold3


def checkpoint_identity(path: str | Path | None = None, release: Release | None = None) -> dict[str, Any]:
    """The release's checkpoint by its name, size and SHA-256, before any OpenFold3 import."""
    release = release or RELEASE
    path = Path(path or CHECKPOINT)
    if path.name != release.checkpoint.name:
        raise ValueError(f"Release {release.name} reads {release.checkpoint.name}, not {path.name}")
    if not path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {path}. Automatic downloads are disabled")
    if path.stat().st_size != release.checkpoint_bytes:
        raise ValueError(f"{path} holds {path.stat().st_size} bytes, not {release.checkpoint_bytes}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != release.checkpoint_sha256:
        raise ValueError(f"The SHA-256 of {path} is {digest}, not {release.checkpoint_sha256}")
    return {"path": str(path), "sha256": digest, "bytes": release.checkpoint_bytes}


def autocast_device(tensor: Any) -> str:
    """The device type of the forward's float32 autocast: the input's in 0.5.0, always "cuda" in 0.4.3.

    On a CPU tensor the "cuda" autocast changes nothing, as in the native 0.4.3 forward.
    """
    if not RELEASE.autocast_from_input:
        return "cuda"
    from openfold3.core.utils.device_utils import autocast_device_type

    return autocast_device_type(tensor)


class Draws:
    """Record every random draw of the native code in call order, or replay a record.

    The patch replaces the torch functions themselves, so it sees each draw whatever module calls it. A draw from a
    file outside ``sites`` raises, so a draw that the port cannot replay never passes unseen. The record keeps the
    quaternion normals of ``sample_rotations``, not the rotations, so the port also runs ``quat_to_rot``.
    """

    def __init__(self, sites: tuple[str, ...] = DRAW_SITES, replay: list[dict[str, Any]] | None = None) -> None:
        self.sites = sites
        self.replaying = replay is not None
        self.queue = list(replay or [])
        self.record: list[dict[str, Any]] = []
        self._stack: ExitStack | None = None

    def _site(self) -> str:
        frame = sys._getframe(2)
        path = frame.f_code.co_filename.replace(os.sep, "/")
        site = next((s for s in self.sites if path.endswith(s)), None)
        if site is None:
            raise RuntimeError(f"A random draw from {path}:{frame.f_lineno} is outside the recorded sites")
        return f"{site}:{frame.f_lineno}"

    def _wrap(self, name: str, original: Any) -> Any:
        def draw(*args: Any, **kwargs: Any) -> Any:
            site = self._site()
            if self.replaying:
                if not self.queue:
                    raise RuntimeError(f"The replay has no draw left for {name} at {site}")
                stored = self.queue.pop(0)
                if (stored["fn"], stored["site"]) != (name, site):
                    raise RuntimeError(f"The replay expected {stored['fn']} at {stored['site']}, not {name} at {site}")
                value = stored["value"].clone()
            else:
                value = original(*args, **kwargs)
            self.record.append({"fn": name, "site": site, "value": value.detach().clone()})
            return value
        return draw

    def __enter__(self) -> Draws:
        import torch

        self._stack = ExitStack()
        for name in DRAW_FUNCTIONS:
            self._stack.enter_context(patch.object(torch, name, self._wrap(name, getattr(torch, name))))
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stack.close()
        if exc[0] is None and self.replaying and self.queue:
            raise RuntimeError(f"The replay left {len(self.queue)} draws unused")

    def arrays(self, prefix: str = "draw") -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
        arrays = {f"{prefix}/{index:04d}": to_numpy(item["value"]) for index, item in enumerate(self.record)}
        listing = [{"fn": item["fn"], "site": item["site"], "shape": list(item["value"].shape),
                    "dtype": str(item["value"].dtype)} for item in self.record]
        return arrays, listing


class Capture:
    """Save the inputs and outputs of named submodules for their first ``calls`` calls.

    A pre-hook copies the inputs before the forward, as the native inference runs in place (inplace_safe, from
    benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:646). Arguments named in ``skip``, such as the batch that
    batch.py stores whole, are listed by name only.
    """

    def __init__(self, model: Any, names: tuple[str, ...], calls: int = 1, skip: tuple[str, ...] = ("batch",)):
        self.model, self.names, self.calls, self.skip = model, names, calls, skip
        self.arrays: dict[str, np.ndarray] = {}
        self.extra: dict[str, Any] = {}
        self.count = dict.fromkeys(names, 0)
        self.handles: list[Any] = []

    def __enter__(self) -> Capture:
        for name in self.names:
            module = self.model.get_submodule(name)
            self.handles.append(module.register_forward_pre_hook(self._before(name, module), with_kwargs=True))
            self.handles.append(module.register_forward_hook(self._after(name), with_kwargs=True))
        return self

    def __exit__(self, *exc: Any) -> None:
        for handle in self.handles:
            handle.remove()

    def _before(self, name: str, module: Any) -> Any:
        signature = inspect.signature(module.forward)

        def hook(_module: Any, args: tuple, kwargs: dict) -> None:
            if self.count[name] < self.calls:
                bound = signature.bind(*args, **kwargs).arguments
                flatten(dict(bound), f"{name}/{self.count[name]}/in", self.arrays, self.extra, skip=self.skip)
        return hook

    def _after(self, name: str) -> Any:
        def hook(_module: Any, _args: tuple, _kwargs: dict, output: Any) -> None:
            if self.count[name] < self.calls:
                flatten(output, f"{name}/{self.count[name]}/out", self.arrays, self.extra)
            self.count[name] += 1
        return hook


class Session:
    """The selected native OpenFold3 release built as its inference runner builds it, with its checkpoint, for one
    group.

    The model and the checkpoint load follow the native inference setup
    (benchmarks-models/openfold3/openfold3/entry_points/experiment_runner.py:667-670,750-794 in 0.5.0,
    benchmarks-models/bioir/3rdparty/openfold-3/openfold3/entry_points/experiment_runner.py:600-603,683-708 in 0.4.3), with the key check
    of tools/openfold3_reference/p2.py:92-102.
    """

    def __init__(self, group: str, recycles: int = 3, samples: int = 5, steps: int = 200, seed: int = 42) -> None:
        threads = cpu_settings()
        self.release = RELEASE
        self.group, self.seed = group, seed
        self.folders = local_folders(CACHE)
        self.tools = tools_identity()
        self.asset = checkpoint_identity(CHECKPOINT)
        self.source, self.openfold3 = import_native()
        self.settings = runner_settings(recycles, samples, steps, seed)
        start = time.perf_counter()
        self.runner, self.keys = self.build()
        self.model = self.runner.lightning_module.model.eval()
        self.resolved = check_resolved(self.model)
        shared = self.model.shared
        self.counts = {"num_recycles": int(shared.num_recycles),
                       "samples": int(shared.diffusion.no_full_rollout_samples),
                       "steps": int(shared.diffusion.no_full_rollout_steps)}
        if self.counts != {"num_recycles": recycles, "samples": samples, "steps": steps}:
            raise RuntimeError(f"The native model resolved the counts {self.counts}")
        state = set(self.model.state_dict())
        self.unsaved_buffers = sorted(name for name, _ in self.model.named_buffers() if name not in state)
        self.load_s = round(time.perf_counter() - start, 1)
        print(f"{group}: built and loaded native OpenFold3 in {self.load_s} s, {threads} threads", flush=True)
        self.threads = threads

    def build(self) -> tuple[Any, dict[str, Any]]:
        from openfold3.core.utils.checkpoint_loading_utils import (
            get_state_dict_from_checkpoint,
            load_checkpoint,
        )
        from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
        from openfold3.entry_points.validator import InferenceExperimentConfig

        config = InferenceExperimentConfig(inference_ckpt_path=Path(self.asset["path"]), **self.settings)
        runner = InferenceExperimentRunner(config, None, None, False, False,
                                           Path(self.folders["TMPDIR"]) / f"parity_{self.group}")
        state_dict, _ = get_state_dict_from_checkpoint(load_checkpoint(Path(self.asset["path"])),
                                                       init_from_ema_weights=True)
        keys = compare_keys(shapes_of(runner.lightning_module.state_dict()), shapes_of(state_dict))
        if not keys["ok"]:
            raise RuntimeError(f"{self.release.checkpoint.name} does not match the {self.release.name} model: {keys}")
        getattr(runner, self.release.load_state_dict)(state_dict)
        return runner, keys

    def meta(self, inputs: dict[str, np.ndarray] | str, **extra: Any) -> dict[str, Any]:
        """The provenance of a dump of this session. ``inputs`` is the arrays fed in, or their SHA-256."""
        import torch

        release = self.release
        return {"native_release": release.name, "native_tag": release.tag, "native_commit": self.source["commit"],
                "native_version": release.version, "native_path": self.source["path"],
                "openfold3_file": self.openfold3.__file__, "native_api": api(release),
                "checkpoint": self.asset["path"], "checkpoint_sha256": self.asset["sha256"],
                "input_sha256": inputs if isinstance(inputs, str) else array_digest(inputs),
                "settings": {"runner": self.settings, "resolved_eval": self.resolved, "counts": self.counts,
                             "threads": self.threads,
                             "seed": self.seed, "dtype": "float32", "device": "cpu",
                             "float32_matmul_precision": torch.get_float32_matmul_precision()},
                "checkpoint_keys": {key: self.keys[key] for key in ("model_keys", "checkpoint_keys")},
                "unsaved_buffers": self.unsaved_buffers, "torch": torch.__version__, **self.tools, **extra}

    def submodule(self, name: str) -> Any:
        return self.model.get_submodule(name)


def api(release: Release | None = None) -> dict[str, Any]:
    """The API settings of a release that the dumps follow, for the meta."""
    release = release or RELEASE
    return {"load_state_dict": release.load_state_dict, "tf32_option": release.tf32_option,
            "transpose_bias": release.transpose_bias, "single_attention": release.single_attention,
            "rollout": release.rollout, "autocast_from_input": release.autocast_from_input}


def cases_from_argv(available: dict[str, Any], argv: list[str] | None = None) -> list[str]:
    """The cases that the command line names, all by default, after ``--release`` selects the release."""
    parser = argparse.ArgumentParser(description="native OpenFold3 parity dumps")
    parser.add_argument("--release", choices=sorted(RELEASES), default=DEFAULT_RELEASE)
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    select(args.release)
    names = args.cases
    unknown = [name for name in names if name not in available]
    if unknown:
        raise SystemExit(f"unknown case {unknown}; the cases are {', '.join(available)}")
    return names or list(available)


def sample_axis(batch: dict[str, Any]) -> dict[str, Any]:
    """The batch with the sample axis that the native forward adds after the trunk.

    As benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:671-676 adds it.
    """
    from openfold3.core.utils.tensor_utils import tensor_tree_map

    batch = dict(batch)
    perm = batch.pop("ref_space_uid_to_perm", None)
    batch = tensor_tree_map(lambda t: t.unsqueeze(1), batch)
    batch["ref_space_uid_to_perm"] = perm
    return batch
