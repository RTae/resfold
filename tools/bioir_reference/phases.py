"""BioIR's phase events for gate 13 of the benchmark, "where the run time goes" (builder item 1).

SF_PHASE_EVENTS=1 makes the adapter hook the top modules of each phase of a BioIR model
(tools/bioir_reference/adapter.py). Each hook records a CUDA event on the current stream at the start and at the end of
a call, with no synchronize, so the hooks leave the forward's work and order as they were. After the forward's final
synchronize, collect() gives each phase's seconds in the ports' schema (benchmarks/run/boltz2_model.py:554-556), and
the rest of the forward as ``other``.

The phase map follows each model's forward in benchmarks-models/bioir/bionemo_ir, at the pinned commit:

- BioIR Boltz-2 (models/boltz2/modeling.py): the input embedder and the seven init modules (:455-480) build the
  embedding. ``token_bonds_type`` exists only with ``bond_type_feature`` (:144). The trunk and the distogram (:492,502)
  form the trunk, the conditioning and the sampler (:507,524) the diffusion, and the confidence module (:546) the
  confidence. With ``recompute_rel_pos``, ``rel_pos`` runs again before the conditioning (:506), and that call counts
  in the embedding.
- BioIR OpenFold3 (models/openfold3/modeling.py): the input embedder (:246), the template embedder, the MSA embedder,
  the MSA module and the pairformer stack (:265,267,273,277) form the trunk. The sampler (:327) is the diffusion and
  the auxiliary heads (:344) are the heads. The recycling linears and norms (:263,275) count in ``other``.
"""

from __future__ import annotations

from typing import Any, Callable

OTHER = "other"
PHASE_MAP = {
    "bioir-boltz2": {
        "input_embedder": "embedding", "s_init": "embedding", "z_init_1": "embedding", "z_init_2": "embedding",
        "rel_pos": "embedding", "token_bonds": "embedding", "token_bonds_type": "embedding",
        "contact_conditioning": "embedding", "trunk": "trunk", "distogram_module": "trunk",
        "diffusion_conditioning": "diffusion", "diffusion_sampler": "diffusion", "confidence_module": "confidence",
    },
    "bioir-openfold3-preview2": {
        "input_embedder": "trunk", "template_embedder": "trunk", "msa_module_embedder": "trunk",
        "msa_module": "trunk", "pairformer_stack": "trunk", "diffusion_sampler": "diffusion", "aux_heads": "heads",
    },
}
OPTIONAL = {"bioir-boltz2": {"token_bonds_type"}}   # the modules that BioIR builds only by its configuration


class PhaseEvents:
    """Timing events around the phase modules of one BioIR model, one list of spans per forward."""

    def __init__(self, model: Any, program: str, event_factory: Callable[..., Any] | None = None) -> None:
        if program not in PHASE_MAP:
            raise ValueError(f"no phase map for the program {program}: one of {', '.join(PHASE_MAP)}")
        if event_factory is None:
            import torch

            event_factory = torch.cuda.Event
        self.event_factory = event_factory
        self.phases = tuple(dict.fromkeys(PHASE_MAP[program].values()))
        self.spans: list[tuple[str, Any, Any]] = []    # (phase, start event, end event) of this forward
        self.open: dict[str, list[Any]] = {}            # the start events of the calls that have not ended
        self.handles: list[Any] = []
        self.hooked: dict[str, str] = {}
        for attribute, phase in PHASE_MAP[program].items():
            module = getattr(model, attribute, None)
            if module is None:
                if attribute in OPTIONAL.get(program, ()):
                    continue
                raise ValueError(f"BioIR's {program} model has no module {attribute}")
            # instance hooks: PairformerModule also forms the confidence stack, so no class may carry a hook
            self.handles.append(module.register_forward_pre_hook(self._start(attribute)))
            self.handles.append(module.register_forward_hook(self._end(attribute, phase)))
            self.hooked[attribute] = phase

    def _record(self) -> Any:
        event = self.event_factory(enable_timing=True)
        event.record()      # on the current stream, as the module's own work
        return event

    def _start(self, attribute: str) -> Callable[..., None]:
        def hook(module, args):
            self.open.setdefault(attribute, []).append(self._record())
        return hook

    def _end(self, attribute: str, phase: str) -> Callable[..., None]:
        def hook(module, args, output):
            self.spans.append((phase, self.open[attribute].pop(), self._record()))
        return hook

    def begin(self) -> None:
        """Clear the spans before a forward."""
        self.spans, self.open = [], {}

    def collect(self, seconds: float) -> dict[str, dict[str, float]]:
        """Each phase's seconds in the forward that took ``seconds``, and the rest as ``other``. Call it after the
        forward's final synchronize, so every event has completed. A module that ran more than once, as in the
        recycling loop, adds every span. ``other`` is not clamped: below zero it shows that the clocks disagree."""
        if any(self.open.values()):
            raise RuntimeError(f"a phase module started and did not end: {sorted(k for k, v in self.open.items() if v)}")
        totals = dict.fromkeys(self.phases, 0.0)
        for phase, start, end in self.spans:
            totals[phase] += start.elapsed_time(end) / 1000      # elapsed_time gives milliseconds
        totals[OTHER] = seconds - sum(totals.values())
        self.spans = []
        return {name: {"seconds": value} for name, value in totals.items()}

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []


# Gate 13's profile window (builder item A5). The adapter folds once more after the measured forwards, under PyTorch's
# profiler (tools/tier2_reference/profile_window.py), with SF_PROFILE_WINDOW=1. WindowRanges then opens the ports'
# ranges on BioIR's modules: ``sf::phase:<name>`` around each call of a phase module of PHASE_MAP, and
# ``sf::<family>:<dtype>`` around each call of a family module. Each range opens with profile_window.phase or
# profile_window.mark, a function-scope range, so the profiler links the Triton and CuTeDSL kernels launched directly
# inside it. A phase range covers its module's calls only, so the work between the phase modules has the phase
# ``none``, where the ports' ranges cover the whole phase.
#
# window_families picks the family modules by class name and by path, at the pinned commit of
# benchmarks-models/bioir/bionemo_ir, with the ports' rules (the module table of benchmarks/run/op_marks.py):
#
# - TriangleMultiplicationNode, TriangleAttentionNode (and its start and end subclasses), OuterProductMean and
#   PairWeightedAveraging (_torch/layers/triangle_nodes.py:75,291, outer_product_mean.py:25,
#   pair_averaging.py:31): triangle_multiplication, triangle_attention, outer_product_mean and msa_attention.
# - AttentionPairBias (_torch/layers/attention.py:322): sampler_attention in the diffusion sampler's token transformer
#   (_torch/layers/transformers/diffusion_transformer.py:138), else single_attention.
# - A transition (_torch/layers/transition.py:67,146,275,385): in the sampler, sampler_transition, from the token
#   transformer (diffusion_transformer.py:168) and the single conditioning of each step (Boltz-2's
#   _torch/layers/conditioning.py:164-166, OpenFold3's :303). The pair conditioning opens no range, as in the ports:
#   Boltz-2's runs once per fold (conditioning.py:109, models/boltz2/modeling.py:170), and OpenFold3's
#   (conditioning.py:277,348-349) runs in each denoiser call (_torch/modules/openfold3/diffusion_module.py:204). So
#   the kernels of OpenFold3's pair conditioning count in the diffusion phase with the range ``none``, once per step.
#   Outside the sampler, transition_z and pair_transition are pair_transition, and transition_s and msa_transition
#   single_transition. Another transition raises, so a new BioIR layout cannot pass unseen.
# - The atom encoder's and decoder's transformer in the sampler (Boltz-2's AtomTransformer,
#   _torch/layers/transformers/atom.py:179,327, OpenFold3's atom_transformer,
#   _torch/modules/openfold3/sequence_local_atom_attention.py:532,762): atom_transformer, one range for the whole call.
# - No range opens inside a family module, in the input embedder (its atom encoder runs once per fold), or in the
#   pair conditioning.
#
# The hooks are instance hooks, as PairformerModule also forms the confidence stack
# (_torch/modules/boltz/confidence.py:377). With BioIR's CUDA graph a replay runs no hook, so the adapter runs no
# window with --cuda-graph.
FAMILIES = ("triangle_multiplication", "triangle_attention", "pair_transition", "outer_product_mean",
            "single_attention", "single_transition", "msa_attention", "sampler_attention", "sampler_transition",
            "atom_transformer")
SAMPLER = "diffusion_sampler"         # the phase module of the denoiser, in both models
SKIPPED = "skipped"                   # a module that opens no range, nor any module inside it
LAYER_FAMILIES = {"TriangleMultiplicationNode": "triangle_multiplication",
                  "TriangleAttentionNode": "triangle_attention", "OuterProductMean": "outer_product_mean",
                  "PairWeightedAveraging": "msa_attention"}
TRANSITIONS = {"Transition", "PairTransition", "MSATransition", "ConditionedTransitionBlock"}
PAIR_TRANSITIONS, SINGLE_TRANSITIONS = {"transition_z", "pair_transition"}, {"transition_s", "msa_transition"}


def family_of(path: str, module: Any) -> str | None:
    """The family of the module at ``path`` in a BioIR model, SKIPPED, or None for a module that opens no range."""
    parts = path.split(".")
    classes = {cls.__name__ for cls in type(module).__mro__}
    sampler = parts[0] == SAMPLER
    if parts[0] == "input_embedder":
        return SKIPPED
    if sampler and ("AtomTransformer" in classes or parts[-1] == "atom_transformer"):
        return "atom_transformer"
    for name, family in LAYER_FAMILIES.items():
        if name in classes:
            return family
    if "AttentionPairBias" in classes:
        return "sampler_attention" if sampler else "single_attention"
    if not classes & TRANSITIONS:
        return None
    owner = parts[-2] if parts[-1].isdigit() else parts[-1]      # the attribute, or the list that holds the module
    if sampler:
        return SKIPPED if owner == "transition_z" else "sampler_transition"
    if parts[0] == "diffusion_conditioning":
        return SKIPPED
    if owner in PAIR_TRANSITIONS:
        return "pair_transition"
    if owner in SINGLE_TRANSITIONS:
        return "single_transition"
    raise ValueError(f"no family for BioIR's transition {path}: the window knows {sorted(PAIR_TRANSITIONS)} and "
                     f"{sorted(SINGLE_TRANSITIONS)} outside the sampler")


def window_families(model: Any) -> dict[str, str]:
    """``{path: family}`` of the modules of ``model`` that open a family range in the window. It raises when a family
    of FAMILIES has no module, as the S0 smoke then finds no time for it."""
    families: dict[str, str] = {}
    closed: list[str] = []          # the prefixes of the subtrees that open no other range
    for path, module in model.named_modules():
        if path.startswith(tuple(closed)):
            continue
        family = family_of(path, module)
        if family is None:
            continue
        closed.append(path + ".")
        if family != SKIPPED:
            families[path] = family
    missing = [family for family in FAMILIES if family not in families.values()]
    if missing:
        raise ValueError(f"BioIR's model has no module of the families {missing}")
    return families


class WindowRanges:
    """The window's ranges on one BioIR model, from its hooks, for one ``with`` block. ``mark`` and ``phase`` are
    profile_window.mark and profile_window.phase. Each range closes in its module's forward hook, which runs even
    when the call raises, and the block closes any range left open and removes every hook."""

    def __init__(self, model: Any, program: str, mark: Callable[..., Any], phase: Callable[[str], Any]) -> None:
        import torch

        if program not in PHASE_MAP:
            raise ValueError(f"no phase map for the program {program}: one of {', '.join(PHASE_MAP)}")
        self.open: list[Any] = []        # the open ranges, oldest first
        self.handles: list[Any] = []
        self.families = window_families(model)

        def first_tensor(args, kwargs):
            return next((value for value in (*args, *kwargs.values()) if isinstance(value, torch.Tensor)), None)

        modules = dict(model.named_modules())
        try:
            for attribute, name in PHASE_MAP[program].items():
                module = getattr(model, attribute, None)
                if module is None:
                    if attribute in OPTIONAL.get(program, ()):
                        continue
                    raise ValueError(f"BioIR's {program} model has no module {attribute}")
                self._hook(module, lambda args, kwargs, name=name: phase(name))
            for path, family in self.families.items():
                self._hook(modules[path], lambda args, kwargs, family=family: mark(family, first_tensor(args, kwargs)))
        except BaseException:
            self.close()
            raise

    def _hook(self, module: Any, opener: Callable[[tuple, dict], Any]) -> None:
        mine: list[Any] = []      # this module's open ranges

        def start(module, args, kwargs):
            scope = opener(args, kwargs)
            scope.__enter__()
            mine.append(scope)
            self.open.append(scope)

        def end(module, args, output):
            if mine:
                self._exit(mine.pop())

        self.handles.append(module.register_forward_pre_hook(start, with_kwargs=True))
        self.handles.append(module.register_forward_hook(end, always_call=True))

    def _exit(self, scope: Any) -> None:
        index = next(i for i in range(len(self.open) - 1, -1, -1) if self.open[i] is scope)
        del self.open[index]
        scope.__exit__(None, None, None)

    def close(self) -> None:
        while self.open:
            self._exit(self.open[-1])
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __enter__(self) -> WindowRanges:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()
