"""The native parts of the port accuracy test's end-to-end check (``tests/accuracy/test_port_accuracy_end_to_end.py``).

The job script runs the real hooks, and these stand-ins play what needs a native environment or a GPU:

- ``batch``: hook 2, the native featuriser. It writes a Boltz-2 batch whose atoms are the rows of the native fixture
  ``boltz2_head.cif``, then ``batch.json`` and ``batch.npz`` last, as ``tools/port_accuracy/batch.py`` does.
- ``reference``: native Boltz-2's CLI. It refuses an input file that the converter did not write, and writes 5
  samples in Boltz-2's layout, named by the input file's stem.
- ``port``: the Boltz-2 port driver. It writes the driver's saved outputs of the batch's atoms and a fit status.
"""

import json
import sys
from pathlib import Path

# The job's stand-ins run this file as a script: its own checkout goes first on the path, before any other
REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tests.accuracy.test_port_accuracy_cif import FIXTURES as CIF  # noqa: E402
from tests.accuracy.test_port_accuracy_cif import batch_of  # noqa: E402
from tests.accuracy.test_port_accuracy_relayout import native_folder  # noqa: E402
from tests.accuracy.test_port_accuracy_write_port import port_outputs  # noqa: E402

ATOMS = 26   # the batch pads the fixture's 24 atoms to 26


def arg(argv, key):
    return argv[argv.index(key) + 1]


def tokens_of(batch):
    with np.load(batch) as data:
        return int(data["feat/atom_to_token"].shape[-1])


def batch(argv):
    inputs, out = Path(arg(argv, "--inputs")), Path(arg(argv, "--out"))
    if not (inputs / "metadata.json").is_file():
        print(f"ValueError: {inputs} holds no converted target")
        return 2
    work = inputs / "batch_work.npz"
    batch_of("boltz2", (CIF / "boltz2_head.cif").read_text(), work, padded=ATOMS)
    (inputs / "batch.json").write_text(json.dumps({"tokens": tokens_of(work), "chains": 4}) + "\n")
    work.replace(out)
    return 0


def reference(argv):
    yaml = Path(argv[argv.index("predict") + 1])
    if not yaml.is_file():
        print(f"FileNotFoundError: no input {yaml}")
        return 1
    native_folder(Path(arg(argv, "--out_dir")), "boltz2", yaml.stem, int(arg(argv, "--seed")))
    return 0


def port(argv):
    port_outputs(Path(arg(argv, "--save-outputs")), int(arg(argv, "--seed")), tokens=tokens_of(arg(argv, "--batch")),
                 padded=ATOMS)
    Path(arg(argv, "--status-json")).write_text(json.dumps(
        {"status": "fit", "failure_class": None, "allocator": "expandable_segments:True",
         "mode": arg(argv, "--mode")}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit({"batch": batch, "reference": reference, "port": port}[sys.argv[1]](sys.argv[2:]))
