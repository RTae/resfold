"""Provenance, conversion and manifest steps for install.sh; commands are in README.md."""

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

KIT_URL = "https://github.com/anthropics/uplifting-biomolecular-modeling"
KIT_COMMIT = "f4f62fa6592ae4938d49b1757bea0cfeff9f468e"
FORK_URL = "https://github.com/sokrypton/alphafold3"
FORK_COMMIT = "bc32b22ff5902e3daffd5d1f7203d7f2ab6cb997"   # stock/PINS.json reference.commit at f4f62fa
HERE = Path(__file__).resolve().parent
LOCKS = {"torch": HERE / "requirements-torch.lock", "jax": HERE / "requirements-jax.lock"}
KIT_LOCKS = {"torch": "af3_torch/environment/requirements-torch.lock",
             "jax": "af3_torch/environment/requirements-jax.lock"}
PINS = "af3_torch/stock/PINS.json"
STRIP_PREFIXES = ("AF3_TORCH_OPT",)   # stack.py:47 at f4f62fa: the package's own switches never reach a model process
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"  # the residue cycle of benchmarks/fuse/official_af3_memory.py:51
PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)\s*(==\s*([^\s\\;]+)|@\s*(\S+))")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def lock_pins(text):
    """{name: version or URL} of every requirement line of a lock. A URL loses its #fragment."""
    pins = {}
    for line in text.splitlines():
        m = PIN_RE.match(line)
        if m:
            name = m.group(1).lower().replace("_", "-")
            pins[name] = m.group(3) if m.group(3) else m.group(4).split("#", 1)[0]
    return pins


def lock_hashed(text):
    """The requirement lines of a lock that carry no --hash=sha256, by name. A hashed lock gives none."""
    unhashed, current, hashed = [], None, False
    for line in text.splitlines() + [""]:
        m = PIN_RE.match(line)
        if m or not line.strip():
            if current and not hashed:
                unhashed.append(current)
            current, hashed = (m.group(1) if m else None), False
        if "--hash=sha256:" in line:
            hashed = True
    return unhashed


def check_locks(kit_src):
    kit_src = Path(kit_src)
    problems = []
    for env, ours in LOCKS.items():
        text = ours.read_text()
        mine, theirs = lock_pins(text), lock_pins((kit_src / KIT_LOCKS[env]).read_text())
        if mine != theirs:
            diff = sorted(set(mine.items()) ^ set(theirs.items()))
            problems.append(f"{ours.name} differs from the kit's {KIT_LOCKS[env]}: {diff[:6]}")
        unhashed = lock_hashed(text)
        if unhashed:
            problems.append(f"{ours.name} has lines without a hash: {unhashed[:6]}")
    commit = json.loads((kit_src / PINS).read_text())["reference"]["commit"]
    if commit != FORK_COMMIT:
        problems.append(f"{PINS} names the fork commit {commit}, not {FORK_COMMIT}")
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    if not problems:
        print(f"locks: {', '.join(f'{p.name} ({len(lock_pins(p.read_text()))} pins)' for p in LOCKS.values())} "
              f"equal the kit's pins at {KIT_COMMIT[:7]}; fork {FORK_COMMIT[:12]}")
    return 1 if problems else 0


def check_checkpoint(manifest):
    rec = json.loads(Path(manifest).read_text())["checkpoint"]
    path = Path(rec["path"])
    if not path.is_file():
        print(f"FAIL: no checkpoint at {path} ({manifest})", file=sys.stderr)
        return 1
    size, digest = path.stat().st_size, sha256(path)
    if size != int(rec["bytes"]) or digest != rec["sha256"]:
        print(f"FAIL: {path} has {size} bytes and SHA-256 {digest}, not {rec['bytes']} and {rec['sha256']} "
              f"({manifest})", file=sys.stderr)
        return 1
    print(f"checkpoint: {path}, {size} bytes, SHA-256 {digest}")
    return 0


def check_digest(path, want):
    path = Path(path)
    if not path.is_file():
        print(f"FAIL: no file at {path}", file=sys.stderr)
        return 1
    got = sha256(path)
    if got != want.strip().lower():
        print(f"FAIL: {path} has SHA-256 {got}, not {want}", file=sys.stderr)
        return 1
    print(f"copied: {path}, SHA-256 {got}")
    return 0


def converter_env(environ, pins):
    """The JAX model-process environment of stack.model_process_env(jax=True) at f4f62fa (stack.py:475-488): the
    caller's minus every AF3_TORCH_OPT* name, plus PINS.json image.env and JAX_PLATFORMS=cpu."""
    env = {k: v for k, v in environ.items() if not k.startswith(STRIP_PREFIXES)}
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.update(pins["image"].get("env", {}))
    env["JAX_PLATFORMS"] = "cpu"
    return env


def convert(kit_src, checkpoint, params):
    pins = json.loads((Path(kit_src) / PINS).read_text())
    spec = pins["variants"]["p2"]["converter"]
    jax_py, repo = os.environ.get("AF3_TORCH_JAX_PY"), os.environ.get("AF3_TORCH_JAX_REPO")
    if not (jax_py and repo and os.access(jax_py, os.X_OK) and (Path(repo) / spec["script"]).is_file()):
        print(f"FAIL: AF3_TORCH_JAX_PY ({jax_py}) and AF3_TORCH_JAX_REPO ({repo}) must name the JAX interpreter and "
              f"the fork checkout with {spec['script']}", file=sys.stderr)
        return 1
    cmd = [jax_py, spec["script"], "--of3_checkpoint", str(checkpoint), "--output_dir", str(params)]
    print(f"convert: {' '.join(cmd)} (cwd {repo})", flush=True)
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=repo, env=converter_env(os.environ, pins)).returncode
    made = Path(params) / pins["variants"]["p2"]["converted"]["file"]
    if rc != 0 or not made.is_file():
        print(f"FAIL: the converter returned {rc} and left {'no ' if not made.is_file() else ''}{made}",
              file=sys.stderr)
        return 1
    print(f"convert: {made}, {made.stat().st_size} bytes, {time.time() - t0:.0f} s")
    return 0


def fold_input(n, name, seed=1):
    """One protein chain of n residues that cycle through the 20 amino acids, with a query-only MSA and no
    templates: the payload of benchmarks/fuse/official_af3_memory.py:130-153. Its dialect version is 2, the
    version and the field set of the kit's own example, af3_torch/inputs/1BRS.json at f4f62fa, as the fork at the
    kit's pin reads that file. install.sh parses one such input with the fork before any GPU job."""
    sequence = "".join(AMINO_ACIDS[i % len(AMINO_ACIDS)] for i in range(int(n)))
    return {
        "name": name,
        "dialect": "alphafold3",
        "version": 2,
        "sequences": [{"protein": {"id": "A", "sequence": sequence, "modifications": [], "templates": [],
                                   "unpairedMsa": f">query\n{sequence}\n", "pairedMsa": ""}}],
        "modelSeeds": [int(seed)],
    }


def write_input(n, name, out):
    Path(out).write_text(json.dumps(fold_input(int(n), name), indent=1) + "\n")
    return 0


def _file(path):
    p = Path(path)
    return {"file": str(p), "sha256": sha256(p), "bytes": p.stat().st_size}


def manifest(out, fields):
    """The install manifest. fields holds key=value pairs from install.sh; a key ending in _file names a file whose
    SHA-256 the manifest records."""
    f = dict(fields)
    envs = Path(f["envs"])
    weights_line = Path(f["weights_log"]).read_text()
    m = re.search(r"^.*WEIGHTS (OK|UNPINNED).*$", weights_line, re.M)
    if not m:
        print(f"FAIL: no WEIGHTS OK or WEIGHTS UNPINNED line in {f['weights_log']}", file=sys.stderr)
        return 1
    asset = json.loads(Path(f["asset_manifest"]).read_text())["checkpoint"]
    conventions = Path(f["params"]) / "of3_conventions.json"
    rec = {
        "schema": 1,
        "installer": "benchmarks/programs/af3_torch_kit/install.sh",
        "cluster": f["cluster"],
        "host": socket.gethostname(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kit": {"url": KIT_URL, "revision": KIT_COMMIT, "sparse": ["af3_torch", "common"]},
        "fork": {"url": FORK_URL, "commit": FORK_COMMIT, "patch_sha256": sha256(f["patch_file"]),
                 "wheel": Path(f["wheel_file"]).name, "wheel_sha256": sha256(f["wheel_file"]),
                 "wheel_source": f.get("wheel_source", "build")},
        "python": {"path": f["python"], "version": platform.python_version() if f["python"] == sys.executable
                   else subprocess.run([f["python"], "-c", "import platform; print(platform.python_version())"],
                                       capture_output=True, text=True).stdout.strip()},
        "uv_version": f["uv_version"],
        "pypi_index": f["pypi_index"],
        "locks": {env: sha256(p) for env, p in LOCKS.items()},
        "freeze": {env: _file(envs / f"{env}-freeze.txt") for env in ("torch", "jax", "run")},
        "xfold_archive_sha256": sha256(f["xfold_file"]),
        "ccd": {"source": f["ccd_source"], "file": f["ccd_file"], "sha256": sha256(f["ccd_file"])},
        "checkpoint": {"path": asset["path"], "sha256": asset["sha256"], "bytes": asset["bytes"],
                       "asset_manifest": f["asset_manifest"]},
        "converted": _file(f["converted_file"]),
        "conventions": _file(conventions) if conventions.is_file() else None,
        "weights_line": m.group(0).strip(),
        "pin_check": "ok",
        "sitecustomize_preexisting": {k: f[f"sitecustomize_{k}"] == "1" for k in ("torch", "jax", "run")},
    }
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"manifest: {out}; converted {rec['converted']['sha256'][:12]}; {rec['weights_line']}")
    return 0


def main(argv):
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    if cmd == "check-locks" and len(args) == 1:
        return check_locks(args[0])
    if cmd == "checkpoint" and len(args) == 1:
        return check_checkpoint(args[0])
    if cmd == "digest" and len(args) == 2:
        return check_digest(*args)
    if cmd == "convert" and len(args) == 3:
        return convert(*args)
    if cmd == "input" and len(args) == 3:
        return write_input(*args)
    if cmd == "manifest" and args and all("=" in a for a in args[1:]):
        return manifest(args[0], [a.split("=", 1) for a in args[1:]])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
