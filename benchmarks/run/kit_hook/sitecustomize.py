"""Install opt-in AF3-torch kit hooks through Python's startup import.

The launcher places this directory on PYTHONPATH; isolated helper probes ignore it.
Hooks use KIT_ variables because the kit rejects unknown AF3_TORCH_OPT names.
Torch comes from the kit's call argument, never from this startup module.

See ../README.md for work preservation, operation profiling and communication counters.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = ".af3_torch_opt_work"   # af3_torch/opt/af3_torch_opt/cli.py:61


def _keep_work():
    import shutil

    rmtree = shutil.rmtree

    def guarded(path, *args, **kwargs):
        if os.path.basename(os.path.normpath(os.fspath(path))) == WORK_DIR:
            sys.stderr.write(f"[kit-hook] kept work={path}\n")
            sys.stderr.flush()
            return None
        return rmtree(path, *args, **kwargs)

    guarded.avoids_symlink_attacks = getattr(rmtree, "avoids_symlink_attacks", False)
    shutil.rmtree = guarded


def _patch_forward_impl(module):
    sys.path.insert(0, _HERE)
    try:
        import kit_op_profile
    finally:
        sys.path.remove(_HERE)
    module._forward_samples = kit_op_profile.wrap_forward_samples(module._forward_samples,
                                                                  os.environ["KIT_OPPROF_DIR"])


def _patch_evidence(module):
    schedule_line = module.schedule_line

    def with_comm_stats(tag, rank, world):
        text = schedule_line(tag, rank, world)
        try:
            from opt_core.mem.rowpair.dist import comm
            line = comm().report()
        except Exception as e:  # noqa: BLE001 - the census line stays; the missing stats are named
            line = f"comm stats unavailable: {type(e).__name__}: {e}"
        print(f"[kit-hook] rank={int(rank)} {line}", flush=True)
        return text

    module.schedule_line = with_comm_stats


def _install_finder(patches):
    import importlib.abc
    import importlib.machinery

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            patch = patches.get(name)
            if patch is None:
                return None
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            if spec is None or spec.loader is None:
                return None
            exec_module = spec.loader.exec_module

            def exec_and_patch(module):
                exec_module(module)
                patch(module)

            spec.loader.exec_module = exec_and_patch
            return spec

    sys.meta_path.insert(0, _Finder())


_patches = {}
if os.environ.get("KIT_KEEP_WORK") == "1":
    _keep_work()
if os.environ.get("KIT_OPPROF_DIR"):
    _patches["forward_impl"] = _patch_forward_impl
if os.environ.get("KIT_COMM_STATS") == "1":
    _patches["opt_core.mem.rowpair.evidence"] = _patch_evidence
if _patches:
    _install_finder(_patches)
