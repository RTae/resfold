"""Pinned native source identities and import roots for the Tier 2 references."""

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Pinned identities of the top-level native submodules: LMI4Boltz and the Boltz-2 and OpenFold3 controls.
# Membership does not select a current Tier 2 arm or authorize execution.
MODEL_SOURCES = {
    "boltz2": {"release": "v2.2.1", "url": "https://github.com/jwohlwend/boltz.git", "model": "boltz2"},
    "lmi4boltz": {"release": "v1.0.0", "url": "https://github.com/tlitfin/lmi4boltz.git", "model": "boltz2"},
    "openfold3": {"release": "v0.5.0", "url": "https://github.com/aqlaboratory/openfold-3.git",
                  "model": "of3-ob-2025-06-30-174k.pt"},
    # Protenix and Chai-1 are no longer submodules here, so they have no identity, and no input, runner or setup
    # path can select them. THIRD_PARTY_NOTICES.md keeps their attribution, and the archive manifest lists
    # the removed phase-0 scripts that ran them.
}
# The native OpenFold3 control of BioIR OpenFold3 preview2: release 0.4.3, which BioIR pins as a nested submodule.
# Its checkpoint of3-p2-155k.pt needs 0.4.3, as 0.5.0 builds another model (the gate's part "OpenFold3 preview2 and
# the BioIR CUDA graph"). Its identity is BioIR's Gitlink, read from BioIR's index: no job checkout holds the nested
# clone, which would land under /home. Its code runs from a clone at the same commit inside its own environment.
NESTED_SOURCES = {
    "openfold3-p2": {"release": "0.4.3", "url": "https://github.com/aqlaboratory/openfold-3.git",
                     "model": "of3-p2-155k.pt", "parent": "benchmarks-models/bioir", "gitlink": "3rdparty/openfold-3",
                     "commit": "0bb17be5199846e806b6347b6e17c6249c88ff1b"},
}


# Exact current CPU setup scope. Neither a source nor a plan qualifies a predictor.
TIER2_ARMS = {
    "bioir-boltz2": dict(name="NVIDIA BioIR Boltz-2", source="bioir", checkpoint="boltz2_conf.ckpt",
                         control="boltz2", tool="tools/bioir_reference/model.py"),
    "bioir-openfold3-preview2": dict(name="NVIDIA BioIR OpenFold3 preview2", source="bioir",
                                   checkpoint="of3-p2-155k.pt", control="benchmarks-models/bioir/3rdparty/openfold-3",
                                   tool="tools/bioir_reference/model.py"),
    "lmi4boltz": dict(name="LMI4Boltz", source="lmi4boltz", checkpoint="boltz2_conf.ckpt",
                      control="boltz2", tool="tools/lmi4boltz_reference/model.py"),
    "megafold": dict(name="MegaFold with random weights", source="megafold", checkpoint=None, control=None,
                     tool="tools/megafold_reference/model.py"),
}


def arm_source_identity(arm: str, repo: str | Path | None = None) -> dict:
    """Check the selected source and its distinct control without native imports."""
    if arm not in TIER2_ARMS:
        raise ValueError(f"Not a selected Tier 2 arm: {arm}")
    root = Path(repo) if repo is not None else REPO
    spec = TIER2_ARMS[arm]
    if spec["source"] == "bioir":
        from tools.bioir_reference.platform import source_identity as bioir_identity

        identity = bioir_identity(root, arm)
    elif arm == "megafold":
        from tools.megafold_reference.preflight import source_identity as megafold_identity

        identity = megafold_identity(root)
    else:
        identity = source_identity(arm, root)
    if spec["control"] == "boltz2":
        control = source_identity("boltz2", root)
    elif arm == "bioir-openfold3-preview2":
        control = dict(path=str(root / spec["control"]), commit=identity["preview2_control_commit"],
                       release="0.4.3", model=spec["checkpoint"])
    else:
        control = None
    return dict(arm=arm, **spec, native_source=identity, native_control=control,
                predictor_ready=False, native_gpu_qualified=False)


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


def nested_source_identity(program, repo=None):
    """The pin of a nested source, read from its parent's Gitlink. It needs no checkout of the nested source.

    It refuses a parent without a checkout, and a nested Gitlink that differs from the pinned commit.
    """
    root = Path(repo) if repo is not None else REPO
    spec = NESTED_SOURCES[program]
    parent = (root / spec["parent"]).resolve()
    if not (parent / ".git").exists():
        raise FileNotFoundError(f"Initialize the pinned {spec['parent']} submodule: "
                                f"git submodule update --init {spec['parent']}")
    rows = _git(parent, "ls-files", "--stage", "--", spec["gitlink"]).splitlines()
    if len(rows) != 1 or rows[0].split(maxsplit=3)[:3] != ["160000", spec["commit"], "0"]:
        raise RuntimeError(f"{spec['parent']}/{spec['gitlink']} is not the Gitlink of {program} at {spec['commit']}")
    return {key: spec[key] for key in ("release", "url", "model", "commit")} | {
        "path": str(parent / spec["gitlink"]), "pinned_by": f"the Gitlink in {spec['parent']}"}


def source_identity(program, repo=None):
    """Refuse a missing, changed or incorrectly pinned upstream checkout."""
    if program in NESTED_SOURCES:
        return nested_source_identity(program, repo)
    root = Path(repo) if repo is not None else REPO
    spec = MODEL_SOURCES[program]
    source = (root / "benchmarks-models" / program).resolve()
    if not (source / ".git").exists():
        raise FileNotFoundError(f"Initialize the pinned {program} submodule: git submodule update --init benchmarks-models/{program}")
    rows = _git(root, "ls-files", "--stage", "--", f"benchmarks-models/{program}").splitlines()
    if len(rows) != 1:
        raise RuntimeError(f"{program} must be one resolved Git submodule")
    fields = rows[0].split(maxsplit=3)
    if len(fields) != 4 or fields[0] != "160000" or fields[2] != "0":
        raise RuntimeError(f"{program} is not a resolved Git submodule")
    commit = _git(source, "rev-parse", "HEAD")
    release_commit = _git(source, "rev-parse", f"{spec['release']}^{{commit}}")
    if commit != fields[1] or commit != release_commit:
        raise RuntimeError(f"{program} checkout differs from its pinned {spec['release']} source")
    if _git(source, "status", "--porcelain", "--untracked-files=no"):
        raise RuntimeError(f"{program} source contains modified tracked files")
    return {**spec, "path": str(source), "commit": commit}


def activate_source(program, repo=None):
    """Use the pinned native implementation with the interpreter's installed dependencies."""
    identity = source_identity(program, repo)
    source = Path(identity["path"])
    import_root = source / "src" if (source / "src").is_dir() else source
    sys.path.insert(0, str(import_root))
    return identity


# MegaFold has no release tag: its preflight checks the commit.
# Its 1x1 model uses seeded random weights (tools/megafold_reference/adapter.py).
MEGAFOLD_MODEL = "megafold_1x1"
_pinned_source_identity = source_identity


def source_identity(program, repo=None):  # noqa: F811
    """Refuse a missing, changed or incorrectly pinned upstream checkout. MegaFold's identity comes from its preflight."""
    if program != "megafold":
        return _pinned_source_identity(program, repo)
    from tools.megafold_reference.preflight import source_identity as megafold_identity

    return {**megafold_identity(Path(repo) if repo is not None else REPO), "model": MEGAFOLD_MODEL}


# Register OpenDDE's released checkpoint; the generic checker validates its submodule.
MODEL_SOURCES["opendde"] = {"release": "v1.2.0", "url": "https://github.com/aurekaresearch/OpenDDE.git",
                            "model": "opendde.pt"}
