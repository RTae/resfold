"""Compare the device code of builds of DeepSpeed's Evoformer attention extension, one row per build and kernel.

    python3 tools/openfold3_reference/kernel_builds.py --cuobjdump CUOBJDUMP --out CSV LABEL=SO LABEL=SO [...]

benchmarks/programs/openfold3/install_p2.sh builds the extension once, for the control of BioIR OpenFold3. For each build, this
script reads the SASS (`cuobjdump -sass`) and the resource usage (`cuobjdump -res-usage`) of every kernel function in
every cubin of the extension. It writes the SHA-256 of each function's SASS and its resource usage to CSV. The first
build is the reference. Each other build gives the same kernels when it holds the same functions, each with the same
SASS and the same resource usage. A build embeds its folders in its host code and its strings, never in a function's
SASS, so a different folder does not count. The script exits 0 when every build gives the same kernels, 1 when one
does not, and 2 on a usage error. It reads the files only, so it runs on a CPU.
"""
import argparse
import csv
import hashlib
import re
import socket
import subprocess
import sys
from pathlib import Path

FUNCTION_SASS = re.compile(r"^\s*Function : (\S+)\s*$")  # cuobjdump -sass opens each function with this line
FUNCTION_USAGE = re.compile(r"^\s*Function (\S+):\s*$")    # cuobjdump -res-usage opens each function with this line
CUBIN = "Fatbin elf code:"                                 # both outputs open each cubin of the file with this line
COMMON = "(common)"   # the row of a cubin's shared resources, such as its global memory, from the "Common:" block
COLUMNS = ["label", "so", "so_sha256", "cubin", "function", "sass_sha256", "sass_lines", "res_usage", "same",
           "host", "commit"]


def sass(text):
    """{(cubin, function): [lines of its SASS]} from the output of cuobjdump -sass."""
    out, cubin, key = {}, 0, None
    for line in text.splitlines():
        if line.strip() == CUBIN:
            cubin, key = cubin + 1, None
        elif m := FUNCTION_SASS.match(line):
            key = (cubin, m.group(1))
            if key in out:
                raise ValueError(f"cubin {cubin} holds two functions named {key[1]}")
            out[key] = []
        elif key is not None and line.strip():
            out[key].append(line.strip())
    return out


def usage(text):
    """{(cubin, function): its resource usage line} from the output of cuobjdump -res-usage, with each cubin's
    "Common:" block as the function COMMON."""
    out, cubin, key = {}, 0, None
    for line in text.splitlines():
        if line.strip() == CUBIN:
            cubin, key = cubin + 1, None
        elif line.strip() == "Common:":
            key = (cubin, COMMON)
        elif m := FUNCTION_USAGE.match(line):
            key = (cubin, m.group(1))
        elif key is not None and line.strip():
            out[key] = " ".join(line.split())
            key = None
    return out


def kernels(cuobjdump, so):
    """{(cubin, function): (SHA-256 of its SASS, its count of SASS lines, its resource usage)} of one build. Each
    cubin's COMMON row has no SASS."""
    def run(flag):
        return subprocess.run([cuobjdump, flag, str(so)], capture_output=True, text=True, check=True).stdout

    code, use = sass(run("-sass")), usage(run("-res-usage"))
    if not code:
        raise ValueError(f"{so} holds no kernel function")
    if set(code) != {key for key in use if key[1] != COMMON}:
        raise ValueError(f"{so}: the SASS and the resource usage name different functions")
    out = {key: (hashlib.sha256("\n".join(lines).encode()).hexdigest(), len(lines), use[key])
           for key, lines in code.items()}
    out.update({key: ("", 0, line) for key, line in use.items() if key[1] == COMMON})
    return out


def compare(builds, cuobjdump):
    """The rows of every build and kernel, and the labels of the builds whose kernels differ from the first build's."""
    host = socket.gethostname()
    here = Path(__file__).resolve().parent
    commit = "none"   # the commit of a checkout that holds this script unchanged

    def git(*args):
        return subprocess.run(["git", "-C", str(here), *args], capture_output=True, text=True)

    if git("ls-files", "--error-unmatch", __file__).returncode == 0 and git("diff", "--quiet", "HEAD", "--",
                                                                            __file__).returncode == 0:
        commit = git("rev-parse", "HEAD").stdout.strip()
    rows, differ, reference = [], [], None
    for label, so in builds:
        found = kernels(cuobjdump, so)
        digest = hashlib.sha256(Path(so).read_bytes()).hexdigest()
        reference = reference or found
        if found != reference:
            differ.append(label)
        for key in sorted(found.keys() | reference.keys()):
            mine, theirs = found.get(key), reference.get(key)
            sha, lines, use = mine if mine else ("missing", 0, "")
            rows.append({"label": label, "so": so, "so_sha256": digest, "cubin": key[0], "function": key[1],
                         "sass_sha256": sha, "sass_lines": lines, "res_usage": use,
                         "same": "yes" if mine is not None and mine == theirs else "no", "host": host,
                         "commit": commit})
    return rows, differ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cuobjdump", required=True, help="the cuobjdump of the CUDA that built the extension")
    ap.add_argument("--out", required=True, type=Path, help="the CSV to write, one row per build and kernel function")
    ap.add_argument("builds", nargs="+", metavar="LABEL=SO", help="the reference build first, then the others")
    args = ap.parse_args(argv)
    builds = [b.split("=", 1) for b in args.builds]
    if len(builds) < 2 or any(len(b) != 2 or not b[0] or not Path(b[1]).is_file() for b in builds):
        ap.error("name two or more builds as LABEL=SO, each SO an existing file")
    if len({label for label, _ in builds}) != len(builds):
        ap.error("give each build its own label")
    rows, differ = compare(builds, args.cuobjdump)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    first = builds[0][0]
    per_build = len({(r["cubin"], r["function"]) for r in rows if r["label"] == first and r["function"] != COMMON})
    for label, _ in builds[1:]:
        verdict = "different kernels" if label in differ else "the same kernels"
        print(f"{label}: {verdict} as {first}, {per_build} functions of the reference build")
    for r in rows:
        if r["same"] == "no":
            print(f"  differs: {r['label']} cubin {r['cubin']} {r['function']}")
    print(f"wrote {args.out}: {len(rows)} rows")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
