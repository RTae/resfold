"""Helpers that several test modules share."""

import contextlib
import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

# The watchdog runs in its own session and waits while its parent is the test process ($1). When that process dies
# without its teardown, for example on SIGKILL, the watchdog ends the watched process group ($2).
WATCHDOG = ('while [ "$(ps -o ppid= -p $$ | tr -d " ")" = "$1" ]; do sleep 0.5; done; '
            'kill -TERM -- "-$2" 2>/dev/null; sleep 5; kill -KILL -- "-$2" 2>/dev/null')


@pytest.fixture(autouse=True)
def _no_inductor_cache_dir(monkeypatch):
    """Importing torch._dynamo sets TORCHINDUCTOR_CACHE_DIR in os.environ (torch/_inductor/runtime/cache_dir_utils.py)
    for the rest of the session. A port test that folds under a TorchDispatchMode imports it. A probe's command and
    clean_env copy the environment, so every test starts without the variable, whatever ran before it."""
    monkeypatch.delenv("TORCHINDUCTOR_CACHE_DIR", raising=False)


@pytest.fixture(scope="session")
def official_params():
    """The released AF3 weights that STREAMFOLD_AF3_WEIGHTS names, loaded once. The parity tests and the operation-error
    tests of the accuracy scripts read them."""
    path = os.environ.get("STREAMFOLD_AF3_WEIGHTS")
    if not path:
        pytest.skip("set STREAMFOLD_AF3_WEIGHTS to the official af3.bin.zst")
    from src.models.af3 import load_official_params

    return load_official_params(path)


@pytest.fixture(scope="session")
def random_af3_params():
    """The random AF3 weights of seed 5, drawn once. Each AF3 test file drew them on its own before, for about 4 s.
    Do not change them in place: ``.to()`` gives a new tree for a test that needs another dtype or device."""
    from src.models.af3 import random_official_params

    return random_official_params(seed=5)


# git exports these to a hook or a `git rebase --exec` command. They tell git which repository to act on.
GIT_LOCATION_VARIABLES = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY",
                          "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_NAMESPACE", "GIT_PREFIX")


def clear_git_location(monkeypatch):
    """Remove the git location variables of the caller from os.environ until MONKEYPATCH undoes its changes."""
    for name in GIT_LOCATION_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="session", autouse=True)
def _no_git_location_in_session():
    """Clear the git location variables once, before any module or session fixture runs git, such as one that
    builds a throwaway checkout."""
    with pytest.MonkeyPatch.context() as monkeypatch:
        clear_git_location(monkeypatch)
        yield


@pytest.fixture(autouse=True)
def _no_git_location(monkeypatch):
    """A git command in a test must act on the folder that it names. An inherited GIT_DIR, for example under
    `git rebase --exec`, sends `git -C tmp_path init` and `config` into the repository of the caller instead."""
    clear_git_location(monkeypatch)


@pytest.fixture(autouse=True)
def _restore_float32_matmul_precision():
    """A driver's main sets torch's global float32 matmul precision (`benchmarks/run/official_model.py:455`). The GPU
    job runs every core test in one process, so a later test would run its float32 products in TF32. Restore the
    precision after each test. A test that never imported torch leaves it alone."""
    torch = sys.modules.get("torch")
    saved = torch.get_float32_matmul_precision() if torch is not None else None
    yield
    torch = sys.modules.get("torch")
    if torch is not None:
        torch.set_float32_matmul_precision(saved or "highest")


def watch_group(proc):
    """A watchdog that ends the process group of PROC, a process started in its own session, if the test process
    dies first. Without it, a fake-Slurm throttle that waits for more lines outlives a killed pytest run."""
    return subprocess.Popen(["bash", "-c", WATCHDOG, "watchdog", str(os.getpid()), str(proc.pid)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def end_watchdog(watchdog):
    """Stop a watchdog of watch_group after the teardown has ended its process group."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(watchdog.pid, signal.SIGKILL)
    watchdog.wait()


def group_outlives_its_owner(owner_code, *args, seconds=20):
    """Run OWNER_CODE in a child Python, which starts a process group and prints its ID. Kill the child with SIGKILL,
    so no teardown runs, and give whether the group still runs after SECONDS. The group ends in any case."""
    owner = subprocess.Popen([sys.executable, "-c", owner_code, *map(str, args)], cwd=REPO, stdout=subprocess.PIPE,
                             text=True)
    group = int(owner.stdout.readline())
    try:
        time.sleep(1)
        os.killpg(group, 0)                                # it runs in its own process group
        owner.kill()
        owner.wait()
        end = time.time() + seconds
        while time.time() < end:
            try:
                os.killpg(group, 0)
            except ProcessLookupError:
                return False
            time.sleep(0.2)
        return True
    finally:
        owner.kill()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(group, signal.SIGKILL)


def load_module(name, path):
    """The module of the file PATH, loaded under NAME outside any package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fakeslurm():
    """tests/fakeslurm.py, the fake Slurm controller, as a module."""
    return load_module("fakeslurm", REPO / "tests" / "fakeslurm.py")


def clean_env(tmp_path, **extra):
    """The environment of a dry run of a Tier 2 shell script: no Slurm, StreamFold or gate variable of the caller."""
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SLURM_", "SF_", "CEILING_", "TIMING_", "TIER2_", "NEXT_", "PYTORCH_"))}
    env.update(BOLTZ_CP_REPO=str(REPO), CEILING_DRY_RUN="1", CEILING_DRIVER_PYTHON=sys.executable,
               CEILING_RUN_ROOT=str(tmp_path / "run"))
    env.update({key: str(value) for key, value in extra.items()})
    return env
