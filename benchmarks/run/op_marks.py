"""Provide port-runner timing switches, operation ranges and the separate profile window.

Wrappers patch the callers' module globals and restore them even after a failure.
Pair conditioning, MSA transitions and opaque atom encoders retain their distinct range rules.
Nested atom attention belongs to its outer transformer; phase ranges distinguish trunk and confidence.
The profile window runs after saved outputs and does not replace completed timing evidence.

See README.md for environment switches and the profile-window workload.
"""

import contextlib
import functools
import importlib
import importlib.util
import os
import re
import sys
from pathlib import Path

TIMED_FORWARDS, OP_MARKS, PROFILE_WINDOW = "SF_TIMED_FORWARDS", "SF_OP_MARKS", "SF_PROFILE_WINDOW"
WINDOW = {"recycles": 0, "steps": 10}   # the profile window's fold
MARKED = "__sf_marked__"   # a wrapper's attribute: the function it wraps
ATOM_TRANSFORMER = "atom_transformer"
OPAQUE = "opaque"   # a family pick: no range for the call, and no range inside it
INPUT_EMBEDDER = "input_embedder"   # the parameter prefix of each port's input embedder
PROFILE_WINDOW_FILE = Path(__file__).resolve().parents[2] / "tools" / "tier2_reference" / "profile_window.py"


def timed_forwards(environ=os.environ) -> int:
    """K of ``SF_TIMED_FORWARDS``, 1 when unset. ValueError for any value but a count of 1 or more."""
    value = environ.get(TIMED_FORWARDS)
    if value is None:
        return 1
    if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
        raise ValueError(f"{TIMED_FORWARDS} must be a count of 1 or more, got {value!r}")
    return int(value)


def switch(name, environ=os.environ) -> bool:
    """Whether the switch ``name`` is on: ``1`` on, unset off. ValueError for any other value."""
    value = environ.get(name)
    if value is not None and value != "1":
        raise ValueError(f"{name} must be 1 or unset, got {value!r}")
    return value == "1"


def transition_family(args, kwargs):
    """``gpu.transition(w, act, ...)``: the pair transition on a 3-D grid without ``update_mask``, else the single
    track's or the MSA's transition."""
    if "update_mask" in kwargs or args[1].dim() != 3:
        return "single_transition"
    return "pair_transition"


def _sampler_atoms(args):
    """``atom_transformer``, or ``OPAQUE`` for a call whose parameter scope (``args[0]``) sits under the input
    embedder."""
    return OPAQUE if getattr(args[0], "prefix", "").startswith(INPUT_EMBEDDER) else ATOM_TRANSFORMER


def boltz2_atom_family(args, kwargs):
    """Boltz-2's ``atom_transformer(p, ...)``: an atom transformer, opaque in the input embedder."""
    return _sampler_atoms(args)


def atom_family(args, kwargs):
    """OpenFold3's ``diffusion_transformer``: an atom transformer with windows, opaque in the input embedder, no range
    without windows."""
    return _sampler_atoms(args) if kwargs.get("windows") is not None else None


def boltz2_sampler_transition(args, kwargs):
    """Boltz-2's ``diffusion._transitions(p, x, count, backend)``: the sampler's transition on the single
    ``[B, N, C]``, no range on the conditioning's pair ``[1, N, N, C]``."""
    return None if args[1].dim() == 4 else "sampler_transition"


def openfold3_sampler_transition(args, kwargs):
    """OpenFold3's ``diffusion._transition(p, x, mask)``: the sampler's transition with the token mask ``[N]``, no
    range with the conditioning's pair mask ``[N, N]``."""
    return None if args[2].dim() == 2 else "sampler_transition"


GPU = "src.stacks.gpu"
TABLE = (   # model ("" for both ports), module, function, family or the function that picks it per call
    ("", GPU, "triangle_multiplication", "triangle_multiplication"),
    ("", GPU, "triangle_attention", "triangle_attention"),
    ("", GPU, "transition", transition_family),
    ("", GPU, "single_attention", "single_attention"),
    ("", GPU, "outer_product_mean", "outer_product_mean"),
    ("", GPU, "msa_attention", "msa_attention"),
    ("boltz2", "src.models.boltz2.atom_attention", "attention_pair_bias", "sampler_attention"),
    ("boltz2", "src.models.boltz2.atom_attention", "conditioned_transition", "sampler_transition"),
    ("boltz2", "src.models.boltz2.diffusion", "_transitions", boltz2_sampler_transition),
    ("boltz2", "src.models.boltz2.atom_attention", "atom_transformer", boltz2_atom_family),
    ("openfold3", "src.models.openfold3.atom_attention", "token_attention", "sampler_attention"),
    ("openfold3", "src.models.openfold3.atom_attention", "conditioned_transition", "sampler_transition"),
    ("openfold3", "src.models.openfold3.diffusion", "_transition", openfold3_sampler_transition),
    ("openfold3", "src.models.openfold3.atom_attention", "diffusion_transformer", atom_family),
)
MODELS = ("boltz2", "openfold3")


def table(model) -> list:
    """The ``(module, function, family)`` rows of ``TABLE`` for ``model``."""
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, got {model!r}")
    return [row[1:] for row in TABLE if row[0] in ("", model)]


_window = []   # profile_window.py, once loaded
_active = {"on": False, "opaque": 0}


def window_module():
    """``tools/tier2_reference/profile_window.py`` of this checkout, loaded once by its path."""
    if not _window:
        spec = importlib.util.spec_from_file_location("sf_profile_window", PROFILE_WINDOW_FILE)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _window.append(module)
    return _window[0]


def _wrap(fn, family, mark, tensor_type):
    @functools.wraps(fn)
    def marked(*args, **kwargs):
        name = family(args, kwargs) if callable(family) else family
        if name is None or _active["opaque"]:
            return fn(*args, **kwargs)
        tensor = next((a for a in args if isinstance(a, tensor_type)), None)
        opaque = name in (ATOM_TRANSFORMER, OPAQUE)
        _active["opaque"] += opaque
        try:
            with contextlib.nullcontext() if name == OPAQUE else mark(name, tensor):
                return fn(*args, **kwargs)
        finally:
            _active["opaque"] -= opaque
    setattr(marked, MARKED, fn)
    return marked


@contextlib.contextmanager
def marks(model):
    """Each function of ``table(model)`` wrapped in its family's range for the block, then restored. Inside another
    ``marks()`` it wraps nothing again."""
    if _active["on"]:
        yield
        return
    import torch

    mark, saved = window_module().mark, []
    try:
        for module_name, name, family in table(model):
            module = importlib.import_module(module_name)
            fn = getattr(module, name)
            saved.append((module, name, fn))
            setattr(module, name, _wrap(fn, family, mark, torch.Tensor))
        _active["on"] = True
        yield
    finally:
        for module, name, fn in reversed(saved):
            setattr(module, name, fn)
        _active.update(on=False, opaque=0)


def marks_if(on, model):
    """``marks(model)`` when ``on``, else a context that does nothing."""
    return marks(model) if on else contextlib.nullcontext()


class PhaseRanges:
    """The ranges ``sf::phase:<name>`` of one fold from its phase-end calls: the first phase of ``names`` opens on
    entry, and each call ``(name)`` closes that phase and opens the next. A call out of order raises. ``open_phase``
    is ``profile_window.phase``, which opens each range."""

    def __init__(self, names, open_phase):
        self.names, self.open_phase, self.index, self.range = list(names), open_phase, 0, None

    def _open(self):
        if self.index < len(self.names):
            self.range = self.open_phase(self.names[self.index])
            self.range.__enter__()

    def __enter__(self):
        self._open()
        return self

    def __call__(self, name):
        if self.index >= len(self.names) or name != self.names[self.index]:
            raise RuntimeError(f"phase {name!r} ended out of the order {self.names}")
        self.range.__exit__(None, None, None)
        self.range, self.index = None, self.index + 1
        self._open()

    def __exit__(self, *exc):
        if self.range is not None:
            self.range.__exit__(None, None, None)
            self.range = None


def profile(fold, *, model, phases, out_dir, label, samples) -> dict:
    """The profile window: ``fold(on_phase)`` once, inside ``marks(model)`` and the phase ranges, under the profiler.
    Returns the window's record of the status file."""
    record = {**WINDOW, "samples": samples}
    try:
        window = window_module()

        def run():
            with marks(model), PhaseRanges(phases, window.phase) as ranges:
                fold(ranges)
        record.update(window.profile_window(run, out_dir=out_dir, label=label))
    except Exception as exc:   # the timed forwards are complete: the window's failure is its own record
        record["error"] = (f"{type(exc).__name__}: {exc}".splitlines() or [""])[0]
        print(f"PROFILE_WINDOW failed: {record['error']}", file=sys.stderr, flush=True)
    return record


# The smoke S0 of gate 13 (stop rule 2). SF_OP_MARKS=smoke folds a cold forward and two warm ones (--warmup and
# SF_TIMED_FORWARDS=2), and only the last runs inside marks(). Each forward saves its outputs, those of outputs.npz, as
# outputs_<k>.npz beside it, k from 1, and its row records ``instrumented`` and ``outputs``. So the smoke compares two
# warm forwards, one with the marks and one without, and a wrapper that a faulty restore left behind cannot reach an
# earlier forward. The runners keep ``1`` for the profile window's marks and for a check of every forward.
SMOKE = "smoke"
SMOKE_FORWARDS = 3


def marks_mode(warmup, timed, environ=os.environ):
    """``SF_OP_MARKS``: True for 1, ``SMOKE`` for smoke, False when unset. ValueError for any other value, and for smoke
    without ``--warmup`` and ``SF_TIMED_FORWARDS=2``."""
    value = environ.get(OP_MARKS)
    if value not in (None, "1", SMOKE):
        raise ValueError(f"{OP_MARKS} must be 1, {SMOKE} or unset, got {value!r}")
    if value != SMOKE:
        return value == "1"
    if not warmup or 1 + timed != SMOKE_FORWARDS:
        raise ValueError(f"{OP_MARKS}={SMOKE} folds {SMOKE_FORWARDS} forwards, a cold one and two warm ones: run with "
                         f"--warmup and {TIMED_FORWARDS}=2")
    return SMOKE


def marks_on(mode, index) -> bool:
    """Whether forward ``index``, from 0, runs inside marks(): every forward with 1, the smoke's last with smoke."""
    return index == SMOKE_FORWARDS - 1 if mode == SMOKE else bool(mode)


def save_forward(mode, row, index, out_dir, save) -> None:
    """With smoke, ``save(path)`` writes forward ``index``'s outputs to ``outputs_<index + 1>.npz`` in ``out_dir``, and
    ``row`` records ``instrumented`` and ``outputs``. Without smoke it does nothing."""
    if mode != SMOKE:
        return
    path = Path(out_dir).absolute() / f"outputs_{index + 1}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path)
    row.update(instrumented=marks_on(mode, index), outputs=str(path))
