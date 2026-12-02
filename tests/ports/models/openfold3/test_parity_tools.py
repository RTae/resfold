"""The native OpenFold3 parity dump tools (tools/parity/openfold3/) on the CPU, without OpenFold3: the release
switch between 0.4.3 with preview2 and 0.5.0 with OpenBind, the provenance that every dump must carry, the writer and
reader, the draw recorder, the input hooks, the synthetic queries, masks and templates, and the settings that turn
every kernel off. No test runs native OpenFold3."""

from __future__ import annotations

import dataclasses
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from tools.parity.openfold3 import _common

GROUPS = ("_common", "batch", "ops", "trunk", "diffusion", "heads", "model", "preflight")
P2 = _common.RELEASES["0.4.3"]
OB = _common.RELEASES["0.5.0"]
META = {"native_release": P2.name, "native_commit": P2.commit, "checkpoint_sha256": P2.checkpoint_sha256,
        "input_sha256": "c" * 64, "settings": {"device": "cpu"}, "tools_commit": "d" * 40}
OVERRIDES = ("STREAMFOLD_OF3_WEIGHTS", "STREAMFOLD_OF3_REFERENCE_DIR", "STREAMFOLD_OF3_REFERENCE_OUT",
             "OF3_PARITY_CACHE", "OF3_PARITY_ENV")


@pytest.fixture(autouse=True)
def default_release(monkeypatch):
    """Each test starts and ends with the default release and no path override."""
    for name in OVERRIDES:
        monkeypatch.delenv(name, raising=False)
    _common.select()
    yield
    monkeypatch.undo()
    _common.select()


@pytest.mark.parametrize("missing", [pytest.param("native_commit", id="native_commit")])
def test_savez_refuses_a_dump_without_its_provenance(tmp_path, missing):
    meta = {key: value for key, value in META.items() if key != missing}
    with pytest.raises(ValueError, match=f"lacks {missing}"):
        _common.savez("ops", "case", {"out": np.zeros(2, np.float32)}, meta, root=tmp_path)
    assert not (tmp_path / "ops" / "case.npz").exists()


class _InPlace(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inner = torch.nn.Identity()

    def forward(self, z, mask=None, batch=None, chunk_size=None):
        z.add_(1.0)
        return self.inner(z) * mask, z.sum()


def test_load_refuses_a_dump_of_another_release(tmp_path):
    _common.select("0.5.0")
    meta = {**META, "native_release": OB.name, "native_commit": OB.commit, "checkpoint_sha256": OB.checkpoint_sha256}
    _common.savez("batch", "protein", {"msa": np.zeros(2, np.float32)}, {**meta, "batch_fields": {}}, root=tmp_path)
    assert _common.load_batch("protein", root=tmp_path)[1]["native_commit"] == OB.commit
    _common.select("0.4.3")
    with pytest.raises(RuntimeError, match="not release 0.4.3"):
        _common.load_batch("protein", root=tmp_path)


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout.strip()


def test_the_clone_check_refuses_another_commit_a_missing_tag_and_a_change(tmp_path):
    clone = tmp_path / "src" / "openfold-3"
    clone.mkdir(parents=True)
    git(clone, "init", "-q")
    (clone / "f.py").write_text("x = 1\n")
    git(clone, "add", "f.py")
    git(clone, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "c")
    head = git(clone, "rev-parse", "HEAD")
    release = dataclasses.replace(P2, commit=head)
    with pytest.raises(subprocess.CalledProcessError):
        _common.clone_identity(release, prefix=tmp_path)           # no tag 0.4.3 yet
    git(clone, "tag", "0.4.3")
    assert _common.clone_identity(release, prefix=tmp_path) == {"release": "0.4.3", "tag": "0.4.3", "commit": head,
                                                                 "path": str(clone)}
    with pytest.raises(RuntimeError, match="is not OpenFold3 0.4.3"):
        _common.clone_identity(P2, prefix=tmp_path)
    (clone / "f.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError, match="modified files"):
        _common.clone_identity(release, prefix=tmp_path)


def test_the_checkpoint_check_reads_the_releases_name_size_and_digest(tmp_path):
    path = tmp_path / P2.checkpoint.name
    path.write_bytes(b"weights")
    release = dataclasses.replace(P2, checkpoint_bytes=7, checkpoint_sha256=hashlib.sha256(b"weights").hexdigest())
    assert _common.checkpoint_identity(path, release)["sha256"] == release.checkpoint_sha256
    with pytest.raises(ValueError, match="bytes"):
        _common.checkpoint_identity(path, P2)
    with pytest.raises(ValueError, match="SHA-256"):
        _common.checkpoint_identity(path, dataclasses.replace(release, checkpoint_sha256="0" * 64))
    other = tmp_path / OB.checkpoint.name
    other.write_bytes(b"weights")
    with pytest.raises(ValueError, match="reads of3-p2-155k.pt"):
        _common.checkpoint_identity(other, release)
