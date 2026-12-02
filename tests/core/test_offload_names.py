"""The guard of the offload rename in ``src/``: no file spells an offload flag or a variable that the offload list
replaced (``src/runtime/offload_list.py``), and AF3's mode flags refuse each old flag, so no run takes a default where
it meant an old setting."""

import argparse
import re

import pytest

from tests.conftest import REPO

OLD = re.compile(r"--offload-whole|--offload-diffusion|--host-logits|SF_PREFETCH_DEPTH|SF_TEMPLATE_OUTPUT_IN_BANDS")


def test_no_file_under_src_spells_an_old_offload_flag_or_variable():
    files = sorted(path for path in (REPO / "src").rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    assert any(path.suffix == ".py" for path in files) and any(path.suffix == ".json" for path in files)
    found = [f"{path.relative_to(REPO)}:{k}" for path in files
             for k, line in enumerate(path.read_text(errors="replace").splitlines(), 1) if OLD.search(line)]
    assert not found, "\n".join(found)


@pytest.mark.parametrize("argv", [["--offload-whole"], ["--offload-whole", "--offload-whole-phases", "diffusion"],
                                  ["--offload-diffusion"], ["--mode", "store", "--host-logits"]])
def test_the_mode_flags_refuse_each_old_flag(argv):
    from src.models.af3.modes import add_mode_arguments

    parser = argparse.ArgumentParser()
    add_mode_arguments(parser, default="auto")
    with pytest.raises(SystemExit) as stop:
        parser.parse_args(argv)
    assert stop.value.code == 2
