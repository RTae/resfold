#!/usr/bin/env python3
"""Write the Boltz-2 release's ``state_dict`` once as a plain file that ``torch.load(weights_only=True)`` reads.

The release ``boltz2_conf.ckpt`` (Boltz v2.2.1, Hugging Face revision 6fdef46, MIT) is a Lightning
checkpoint whose ``hyper_parameters`` hold omegaconf objects, so the StreamFold reader cannot load it
with ``weights_only=True``. ``write`` runs in the native Boltz-2 environment, which has omegaconf:

1. it checks the release SHA-256;
2. it loads the release, which is now a known file, with ``weights_only=False``;
3. it checks that ``callbacks['EMA']['ema_weights']`` equals ``state_dict`` bit for bit, as native
   predicts from ``state_dict`` with ``ema=False`` (``benchmarks-models/boltz2/src/boltz/main.py:1314-1325``);
4. it checks every name, shape and dtype against ``src/models/boltz2/param_inventory.json``;
5. it saves a plain dict of contiguous copies under a temporary name, then renames it, and writes the
   sidecar ``<out>.json`` with both SHA-256 values last. It never overwrites a file.

``check`` runs in the StreamFold environment and loads the written file with the package reader
(``src/models/boltz2/weights.py``), which checks the sidecar SHA-256 and the inventory again.

Usage, from the repository root::

    <native python> tools/parity/boltz2/state_dict.py write --release .../boltz2_conf.ckpt \\
        --out .../boltz2_conf.state_dict.pt
    <StreamFold python> tools/parity/boltz2/state_dict.py check .../boltz2_conf.state_dict.pt

Keep both files out of the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
INVENTORY = ROOT / "src" / "models" / "boltz2" / "param_inventory.json"
# The release file; the same value as src.models.boltz2.weights.RELEASE_SHA256. ``write`` imports no
# StreamFold module, so that it runs in the native environment alone.
RELEASE_SHA256 = "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1"


def sha256(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_inventory(state, expected: dict) -> None:
    """Refuse a state dict whose names, order, shapes or dtypes differ from ``expected``."""
    missing = [key for key in expected if key not in state]
    extra = [key for key in state if key not in expected]
    if missing or extra:
        raise KeyError(f"the state dict does not match the inventory: missing {missing}, extra {extra}")
    if list(state) != list(expected):
        raise ValueError("the state dict holds the inventory's keys in another order")
    wrong = [key for key, t in state.items()
             if list(t.shape) != expected[key][0] or str(t.dtype).removeprefix("torch.") != expected[key][1]]
    if wrong:
        raise ValueError(f"shapes or dtypes differ from the inventory: {wrong}")


def check_ema(checkpoint) -> int:
    """Check that the EMA weights equal ``state_dict`` bit for bit. Returns the EMA step."""
    import torch

    state = checkpoint["state_dict"]
    ema = checkpoint["callbacks"]["EMA"]
    weights = ema["ema_weights"]
    if set(weights) != set(state):
        raise KeyError(f"EMA and state_dict keys differ: {sorted(set(weights) ^ set(state))[:10]}")
    differ = [key for key in state if not torch.equal(weights[key], state[key])]
    if differ:
        raise ValueError(f"{len(differ)} EMA tensors differ from state_dict, e.g. {differ[:5]}")
    return int(ema["cur_step"])


def write(release: Path, out: Path, *, expected_sha256: str = RELEASE_SHA256, inventory: Path = INVENTORY) -> dict:
    import torch

    sidecar = out.with_suffix(".json")
    for path in (out, sidecar):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    start = time.time()
    release_sha = sha256(release)
    if release_sha != expected_sha256:
        raise ValueError(f"SHA-256 of {release} is {release_sha}, expected {expected_sha256}")
    checkpoint = torch.load(release, map_location="cpu", mmap=True, weights_only=False)
    ema_step = check_ema(checkpoint)
    state = checkpoint["state_dict"]
    check_inventory(state, json.loads(inventory.read_text()))
    plain = {key: tensor.detach().clone().contiguous() for key, tensor in state.items()}
    temporary = out.with_name(f".{out.name}.partial")
    torch.save(plain, temporary)
    state_sha = sha256(temporary)
    os.replace(temporary, out)
    record = {
        "release": str(release.resolve()), "release_sha256": release_sha,
        "state_dict": str(out.resolve()), "state_dict_sha256": state_sha, "state_dict_bytes": out.stat().st_size,
        "keys": len(plain), "parameters": sum(t.numel() for t in plain.values()),
        "tensor_bytes": sum(t.numel() * t.element_size() for t in plain.values()),
        "ema_cur_step": ema_step, "ema_equals_state_dict": True,
        "pytorch_lightning_version": checkpoint.get("pytorch-lightning_version"),
        "torch": torch.__version__, "writer": "tools/parity/boltz2/state_dict.py",
        "seconds": round(time.time() - start, 1),
    }
    partial = sidecar.with_name(f".{sidecar.name}.partial")
    partial.write_text(json.dumps(record, indent=1) + "\n")
    os.replace(partial, sidecar)
    return record


def check(path: Path) -> dict:
    sys.path.insert(0, str(ROOT))
    from src.models.boltz2 import load_params

    start = time.time()
    params = load_params(path)
    return {"state_dict": str(path), "sha256": params.source_sha256, "tensors": params.num_tensors(),
            "parameters": params.num_elements(), "repacked_modules": len(params.packed),
            "seconds": round(time.time() - start, 1)}


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = cli.add_subparsers(dest="command", required=True)
    w = commands.add_parser("write", help="write the plain state dict and its sidecar (native environment)")
    w.add_argument("--release", type=Path, required=True)
    w.add_argument("--out", type=Path, required=True)
    c = commands.add_parser("check", help="load the written file with the StreamFold reader")
    c.add_argument("path", type=Path)
    return cli


def main(argv=None) -> int:
    args = parser().parse_args(argv)
    result = write(args.release, args.out) if args.command == "write" else check(args.path)
    print(json.dumps(result, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
