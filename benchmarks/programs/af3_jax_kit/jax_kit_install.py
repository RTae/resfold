"""Verify reused PyTorch-kit assets and record the JAX-kit install; commands are in README.md."""

import json
import platform
import re
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "af3_torch_kit"))
import kit_install as torch_kit  # noqa: E402

KIT_URL, KIT_COMMIT, FORK_URL, FORK_COMMIT = torch_kit.KIT_URL, torch_kit.KIT_COMMIT, torch_kit.FORK_URL, torch_kit.FORK_COMMIT
FORK_TAG = "v3.1.4"                                     # af3_jax/stock/PINS.json:6 at f4f62fa
LOCK = HERE / "requirements.lock"
KIT_LOCK = "af3_jax/environment/requirements.lock"
PINS = "af3_jax/stock/PINS.json"
PATCHES = ["patches/04_of3_empty_template_restype_gap.diff"]   # PINS.json:21-33: the one stock patch
TORCH_INSTALLER = "benchmarks/programs/af3_torch_kit/install.sh"
PACKAGE = "alphafold3"                                  # the fork's package, in its source's src/ and in its wheel
PARAMS_FILE = "of3_ported_weights.bin.zst"             # af3_jax/opt/af3_jax_opt/variants.py:12 at f4f62fa
MODES = ("off", "exact", "fast", "big")
NO_GPU = "no NVIDIA GPU visible (nvidia-smi)"           # af3_jax/opt/af3_jax_opt/stack.py:270-274 at f4f62fa
# variants.py:127-136 at f4f62fa: `WEIGHTS weights=p2 sha256=<12> (pinned)` or `WEIGHTS weights sha256=<12> NOT PINNED ...`
WEIGHTS_RE = re.compile(r"^\[af3-jax-opt\] WEIGHTS weights(?:=\S+)? sha256=([0-9a-f]{12})\b.*$", re.M)
CARRY_RE = re.compile(r"^\[af3-jax-opt\] CARRY status=(\S+)", re.M)   # cli.py:274 at f4f62fa


def check_locks(kit_src):
    kit_src = Path(kit_src)
    problems = []
    text = LOCK.read_text()
    mine, theirs = torch_kit.lock_pins(text), torch_kit.lock_pins((kit_src / KIT_LOCK).read_text())
    if mine != theirs:
        diff = sorted(set(mine.items()) ^ set(theirs.items()))
        problems.append(f"{LOCK.name} differs from the kit's {KIT_LOCK}: {diff[:6]}")
    unhashed = torch_kit.lock_hashed(text)
    if unhashed:
        problems.append(f"{LOCK.name} has lines without a hash: {unhashed[:6]}")
    upstream = json.loads((kit_src / PINS).read_text())["upstream"]
    if upstream.get("commit") != FORK_COMMIT or upstream.get("tag") != FORK_TAG:
        problems.append(f"{PINS} names the fork {upstream.get('tag')} at {upstream.get('commit')}, not {FORK_TAG} at "
                        f"{FORK_COMMIT}")
    patches = [p.get("file") for p in upstream.get("patches") or []]
    if patches != PATCHES:
        problems.append(f"{PINS} names the patches {patches}, not {PATCHES}")
    archive = kit_src / "af3_jax" / "stock" / upstream["archive"]["file"]
    if not archive.is_file() or archive.stat().st_size != int(upstream["archive"]["bytes"]):
        problems.append(f"no source archive of {upstream['archive']['bytes']} bytes at {archive}")
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    if not problems:
        print(f"lock: {LOCK.name} ({len(mine)} pins) equals the kit's pins at {KIT_COMMIT[:7]}; fork {FORK_TAG} "
              f"{FORK_COMMIT[:12]} with patch 04; archive {archive.name}")
    return 1 if problems else 0


def check_torch_install(manifest, wheel, cluster):
    """The PyTorch kit's install that this install reuses: one kit revision and fork commit, this cluster, the wheel
    that its manifest names, and its dictionary and converted weights with their SHA-256. Prints the paths for
    install.sh as key=value lines on stdout."""
    m = json.loads(Path(manifest).read_text())
    problems = []
    if m.get("installer") != TORCH_INSTALLER:
        problems.append(f"{manifest} comes from {m.get('installer')}, not {TORCH_INSTALLER}")
    if (m.get("kit") or {}).get("revision") != KIT_COMMIT:
        problems.append(f"{manifest} names the kit at {(m.get('kit') or {}).get('revision')}, not {KIT_COMMIT}")
    fork = m.get("fork") or {}
    if fork.get("commit") != FORK_COMMIT:
        problems.append(f"{manifest} names the fork at {fork.get('commit')}, not {FORK_COMMIT}")
    if m.get("cluster") != cluster:
        problems.append(f"{manifest} is the install of {m.get('cluster')}, not of {cluster}")
    wheel = Path(wheel)
    if wheel.name != fork.get("wheel"):
        problems.append(f"the wheel {wheel.name} is not the manifest's {fork.get('wheel')}")
    for what, path, want in (("wheel", wheel, fork.get("wheel_sha256")),
                             ("dictionary", (m.get("ccd") or {}).get("file"), (m.get("ccd") or {}).get("sha256")),
                             ("converted weights", (m.get("converted") or {}).get("file"),
                              (m.get("converted") or {}).get("sha256"))):
        if not path or not want or not Path(path).is_file():
            problems.append(f"no {what} file at {path} (its manifest names it with SHA-256 {want})")
        elif torch_kit.sha256(path) != want:
            problems.append(f"{path} has another SHA-256 than {want}, the manifest's {what}")
    converted = Path((m.get("converted") or {}).get("file") or "")
    if converted.name != PARAMS_FILE:
        problems.append(f"the converted file {converted} is not named {PARAMS_FILE}, the name --model_dir reads")
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    if problems:
        return 1
    print(f"torch install: {manifest}; wheel {wheel.name}; dictionary and converted weights "
          f"{m['converted']['sha256'][:12]} checked", file=sys.stderr)
    print(f"model_dir={converted.parent}\nccd_file={m['ccd']['file']}\nccd_sha256={m['ccd']['sha256']}\n"
          f"converted_sha256={m['converted']['sha256']}")
    return 0


def wheel_source(wheel, src):
    """Every .py file of the wheel's alphafold3 package equals the file of the kit's patched source (the archive and
    patch 04, af3_jax/stock/unpack_src.sh:15-25 at f4f62fa), byte for byte. A source file that the wheel leaves out
    must be a test (*_test.py): the fork's wheel leaves out alphafold3/model/of3_weight_converter_test.py."""
    root = Path(src) / "src"
    source = {str(p.relative_to(root)): p for p in (root / PACKAGE).rglob("*.py") if "test_data" not in p.parts}
    problems, equal = [], 0
    with zipfile.ZipFile(wheel) as z:
        packed = {n: z.read(n) for n in z.namelist() if n.startswith(f"{PACKAGE}/") and n.endswith(".py")}
    for name, data in sorted(packed.items()):
        if name not in source:
            problems.append(f"{name} is in the wheel but not in {root}")
        elif source[name].read_bytes() != data:
            problems.append(f"{name} differs between the wheel and {root}")
        else:
            equal += 1
    left_out = sorted(set(source) - set(packed))
    problems += [f"{name} of {root} is not in the wheel" for name in left_out if not name.endswith("_test.py")]
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    if not problems:
        print(f"wheel source: {equal} .py files of {Path(wheel).name} equal {root}"
              + (f"; tests left out of the wheel: {', '.join(left_out)}" if left_out else ""))
    return (1 if problems else 0), equal


def check_reports(directory, converted_sha):
    """{mode: record} of the four `run.sh check --json` calls in DIRECTORY (check_<mode>.json the report on stdout,
    .err the lines on stderr, .rc the exit code), and the problems. A login node shows no GPU, so the kit refuses with
    exit 3 (cli.py:274-276 at f4f62fa). The report is the JSON from the first "{" of stdout, as run.sh may print its
    jit cache line there first (af3_jax/run.sh:65 at f4f62fa). That passes only when the missing GPU is the one reason, the weights are ours
    and every kit file is carried. Exit 0 passes on a node with a GPU."""
    directory, records, problems = Path(directory), {}, []
    for mode in MODES:
        rc = int((directory / f"check_{mode}.rc").read_text().strip())
        err = (directory / f"check_{mode}.err").read_text()
        try:
            text = (directory / f"check_{mode}.json").read_text()   # run.sh's jit cache line may come first
            rep = json.loads(text[text.index("{"):]) if "{" in text else json.loads(text)
        except ValueError:
            first = next((ln for ln in err.splitlines() if ln.strip()), "nothing on stderr")
            problems.append(f"{mode}: no JSON report, exit {rc}: {first}")
            continue
        params = rep.get("params") or {}
        weights = WEIGHTS_RE.search(err)
        carry = CARRY_RE.search(err)
        if rc not in (0, 3) or (rc == 0) != bool(rep.get("active")):
            problems.append(f"{mode}: exit {rc} with active={rep.get('active')}")
        elif rc == 3 and rep.get("reason") != NO_GPU:
            problems.append(f"{mode}: refused for {rep.get('reason')!r}, not only {NO_GPU!r}")
        if not params.get("present") or params.get("sha256") != converted_sha:
            problems.append(f"{mode}: the kit read the weights {params.get('sha256')} at {params.get('dir')}, not "
                            f"{converted_sha}")
        if not weights or weights.group(1) != converted_sha[:12]:
            problems.append(f"{mode}: no WEIGHTS line with sha256={converted_sha[:12]}")
        if not carry or carry.group(1) != "ok":
            problems.append(f"{mode}: CARRY status={carry.group(1) if carry else 'absent'}, not ok")
        records[mode] = {"rc": rc, "active": bool(rep.get("active")), "reason": rep.get("reason"),
                         "pinned": params.get("pinned"), "weights_line": weights.group(0).strip() if weights else None,
                         "levers": rep.get("levers_applied") or [], "region": rep.get("region")}
    return records, problems


def checks(directory, converted_sha, out):
    records, problems = check_reports(directory, converted_sha)
    for p in problems:
        print(f"FAIL: {p}", file=sys.stderr)
    if problems:
        return 1
    Path(out).write_text(json.dumps(records, indent=1) + "\n")
    for mode, r in records.items():
        print(f"check {mode}: exit {r['rc']} ({r['reason'] or 'active'}); {r['weights_line']}")
    return 0


def manifest(out, fields):
    """The manifest follows the PyTorch kit's keys (benchmarks/programs/af3_torch_kit/kit_install.py:182-207).
    The kit job reads its converted.sha256."""
    f = dict(fields)
    envs = Path(f["envs"])
    checked = json.loads(Path(f["checks_file"]).read_text())
    pins = json.loads(Path(f["pins_file"]).read_text())
    if pins.get("ok") is not True:
        print(f"FAIL: the kit's pin check is not met ({f['pins_file']})", file=sys.stderr)
        return 1
    torch_manifest = json.loads(Path(f["torch_manifest"]).read_text())
    converted = torch_kit._file(f["converted_file"])
    pinned = {r["pinned"] for r in checked.values()}
    rc, equal = wheel_source(f["wheel_file"], f["fork_src"])
    if rc:
        return 1
    rec = {
        "schema": 1,
        "installer": "benchmarks/programs/af3_jax_kit/install.sh",
        "cluster": f["cluster"],
        "host": socket.gethostname(),
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kit": {"url": KIT_URL, "revision": KIT_COMMIT, "sparse": ["af3_jax", "common"]},
        "fork": {"url": FORK_URL, "commit": FORK_COMMIT, "tag": FORK_TAG, "patch_sha256": torch_kit.sha256(f["patch_file"]),
                 "wheel": Path(f["wheel_file"]).name, "wheel_sha256": torch_kit.sha256(f["wheel_file"]),
                 "wheel_source": "copied from the PyTorch kit's install",
                 "wheel_py_files_equal": equal},
        "python": {"path": f["python"], "version": subprocess.run(
            [f["python"], "-c", "import platform; print(platform.python_version())"], capture_output=True,
            text=True).stdout.strip() if f["python"] != sys.executable else platform.python_version()},
        "uv_version": f["uv_version"],
        "pypi_index": f["pypi_index"],
        "locks": {"stock": torch_kit.sha256(LOCK)},
        "freeze": {env: torch_kit._file(envs / f"{env}-freeze.txt") for env in ("stock", "run")},
        "ccd": {"source": "copied", "file": f["ccd_file"], "sha256": torch_kit.sha256(f["ccd_file"])},
        "converted": converted,
        "model_dir": str(Path(f["converted_file"]).parent),
        "torch_manifest": {"path": f["torch_manifest"], "sha256": torch_kit.sha256(f["torch_manifest"]),
                           "cluster": torch_manifest.get("cluster")},
        "pins": {"met": pins.get("met"), "ok": pins.get("ok"), "drift": pins.get("drift") or [],
                 "notes": (pins.get("interpreter") or {}).get("notes", []) + (pins.get("env") or {}).get("notes", [])},
        "checks": checked,
        "weights_line": checked["exact"]["weights_line"],
        "weights_pinned": pinned.pop() if len(pinned) == 1 else None,
        "sitecustomize_preexisting": {k: f[f"sitecustomize_{k}"] == "1" for k in ("stock", "run")},
    }
    Path(out).write_text(json.dumps(rec, indent=1) + "\n")
    print(f"manifest: {out}; converted {converted['sha256'][:12]}; {rec['weights_line']}")
    return 0


def main(argv):
    cmd, args = (argv[0], argv[1:]) if argv else ("", [])
    if cmd == "check-locks" and len(args) == 1:
        return check_locks(args[0])
    if cmd == "torch-install" and len(args) == 3:
        return check_torch_install(*args)
    if cmd == "wheel-source" and len(args) == 2:
        return wheel_source(*args)[0]
    if cmd == "checks" and len(args) == 3:
        return checks(*args)
    if cmd == "input" and len(args) == 3:
        return torch_kit.write_input(*args)
    if cmd == "manifest" and args and all("=" in a for a in args[1:]):
        return manifest(args[0], [a.split("=", 1) for a in args[1:]])
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
