"""The offload list: the tensors that live in host memory and the phases where they do, for one run.

``--offload`` takes a comma list of items. Each item is ``tensor:phases``, the phases joined by ``+``, for example
``pair:diffusion+confidence``. ``none``, the default, keeps every tensor on the GPU, and it stands alone. :func:`parse`
checks a list against one model's :class:`Rules` (``src/models/<model>/offload_rules.py``) and sorts it, so one set of
items gives one text, one run ID and one record. The settings that move no tensor stay flags of their own: ``--chain``,
``--sampler-bands``, ``--template-output`` and ``--prefetch``.

This module imports only the standard library. ``bench.py`` runs on a login node without torch (``src/cli.py:1-3,28``),
and the front ends load their helpers by path (``benchmarks/bench.py:207-218``,
``benchmarks/run/streamfold_run.py:208-212``). It also has no ``from __future__ import annotations``: a dataclass
module that a loader runs by path without ``sys.modules`` must evaluate its annotations itself.

    Item, Offload     one item, and a checked list with its settings
    Rules             one model's items and the checks that only it needs
    parse, from_args  a checked list from its text and its settings, or from the flags of add_arguments
    add_arguments     the flags of a model's rules
    run_id            the configuration ID of a run, such as S-offload-pair-diffusion-confidence
    reader_name       the words of a configuration in the notes and figures
"""

import argparse
from dataclasses import dataclass

__all__ = ["CHAINS", "NONE", "PHASES", "PREFETCH_DEPTHS", "SWITCHES", "TEMPLATE_OUTPUTS", "TENSORS", "Item",
           "Offload", "OffloadError", "Rules", "add_arguments", "from_args", "parse", "reader_name", "run_id"]

# The phases that the memory records measure (benchmarks/run/official_model.py:309,317,327). The trunk holds the
# template module, the MSA module and the pairformer.
PHASES = ("trunk", "diffusion", "confidence")
TENSORS = ("pair", "logits", "msa", "operand", "template-sum")   # the one order of a sorted list
CHAINS = ("all", "none")                 # --chain
SWITCHES = ("on", "off")                 # --sampler-bands
TEMPLATE_OUTPUTS = ("bands", "whole")    # --template-output
PREFETCH_DEPTHS = (0, 1, 2, 3)           # --prefetch
NONE = "none"
DEFAULT_PREFETCH = 1                     # one band ahead (src/runtime/constants.py, DEFAULT_PREFETCH_DEPTH)

_MODE_IDS = {"store": "S", "recompute": "S-recompute", "auto": "S-auto"}
_TENSOR_WORDS = {"pair": "pair", "logits": "logits", "msa": "MSA", "operand": "operand b",
                 "template-sum": "template sum"}
# The settings that an item may need (Rules.needs_settings): the Offload field and the flag that sets it
_SETTING_FLAGS = {"chain": "--chain", "template_output": "--template-output"}


class OffloadError(ValueError):
    """A list or a flag that the code cannot run. The message names the rule."""


@dataclass(frozen=True)
class Item:
    """One tensor in host memory and the phases where it lives there, in :data:`PHASES` order."""

    tensor: str
    phases: tuple[str, ...]

    def __post_init__(self):
        if self.tensor not in TENSORS:
            raise OffloadError(f"an item's tensor is one of {', '.join(TENSORS)}, not {self.tensor!r}")
        if not self.phases or len(set(self.phases)) != len(self.phases) or not set(self.phases) <= set(PHASES):
            raise OffloadError(f"an item's phases are one or more of {', '.join(PHASES)}, each once, not "
                               f"{'+'.join(self.phases)!r}")
        object.__setattr__(self, "phases", tuple(phase for phase in PHASES if phase in self.phases))

    @property
    def text(self) -> str:
        """``tensor:phase+phase``, for example ``pair:trunk+diffusion+confidence``."""
        return f"{self.tensor}:{'+'.join(self.phases)}"


@dataclass(frozen=True)
class Offload:
    """A checked offload list and its settings. :func:`parse` makes one.

    ``items`` holds one item per tensor, in :data:`TENSORS` order. ``chain`` is ``all`` or ``none`` when an item keeps
    the pair in host memory in the trunk, else None. ``sampler_bands`` is True when an item implies the sampler's bands
    or ``--sampler-bands on`` asks for them, and ``sampler_bands_flag`` is True only in the second case: the flag, the
    ID and the name then say so. ``template_output`` is ``bands`` or ``whole`` when the pair is in host memory in the
    trunk, else None. ``prefetch`` is the bands that each copy loads ahead.
    """

    items: tuple[Item, ...] = ()
    chain: str | None = None
    sampler_bands: bool = False
    template_output: str | None = None
    prefetch: int = DEFAULT_PREFETCH
    sampler_bands_flag: bool = False

    @property
    def text(self) -> str:
        """The canonical ``--offload`` value: ``none``, or the item texts joined by ``,``."""
        return ",".join(item.text for item in self.items) or NONE

    def phases(self, tensor: str) -> tuple[str, ...]:
        """The phases of the item of ``tensor``, or ``()`` when the list has none."""
        return next((item.phases for item in self.items if item.tensor == tensor), ())

    def has(self, item_text: str) -> bool:
        """True when the list holds the item ``item_text``, for example ``logits:diffusion``."""
        return any(item.text == item_text for item in self.items)

    def flags(self) -> list[str]:
        """The canonical driver flags: ``--offload`` and its text, then only the settings that are not the default."""
        flags = ["--offload", self.text]
        if self.chain == "none":
            flags += ["--chain", "none"]
        if self.sampler_bands_flag:
            flags += ["--sampler-bands", "on"]
        if self.template_output == "whole":
            flags += ["--template-output", "whole"]
        if self.prefetch != DEFAULT_PREFETCH:
            flags += ["--prefetch", str(self.prefetch)]
        return flags


@dataclass(frozen=True)
class Rules:
    """One model's offload table: the items it runs and the checks that only it needs.

    ``items`` holds the legal item texts. ``store_only`` items need ``--mode store``. ``auto_items`` are the items that
    ``--mode auto`` takes. An item of ``implies_sampler_bands`` builds the sampler's bands itself. ``sampler_bands``,
    ``template_output`` and ``prefetch`` say whether the model has the flag of that name. Each entry of ``needs`` is
    ``(item, the items one of which it needs, the reason)``. Each entry of ``needs_settings`` is ``(item, a setting,
    its value, the reason)``: the item runs only with that value of the :class:`Offload` field ``chain`` or
    ``template_output``, read after the defaults apply, so a default never stands for the value.
    """

    items: tuple[str, ...]
    store_only: tuple[str, ...] = ()
    auto_items: tuple[str, ...] = ()
    implies_sampler_bands: tuple[str, ...] = ()
    sampler_bands: bool = False
    template_output: bool = False
    prefetch: bool = False
    needs: tuple[tuple[str, tuple[str, ...], str], ...] = ()
    needs_settings: tuple[tuple[str, str, str, str], ...] = ()

    def __post_init__(self):
        named = [*self.store_only, *self.auto_items, *self.implies_sampler_bands]
        for item, needed, _ in self.needs:
            named += [item, *needed]
        named += [item for item, *_ in self.needs_settings]
        unknown = sorted(set(named) - set(self.items))
        if unknown:
            raise ValueError(f"the rules name {', '.join(unknown)}, which are not among their items")
        settings = sorted({setting for _, setting, *_ in self.needs_settings} - set(_SETTING_FLAGS))
        if settings:
            raise ValueError(f"an item needs one of the settings {', '.join(_SETTING_FLAGS)}, not "
                             f"{', '.join(settings)}")


def _item(text: str) -> Item:
    """One item from its text. Rule 2: a known tensor and known phases, no phase twice."""
    tensor, colon, phases = text.partition(":")
    names = phases.split("+") if colon else []
    if not colon or tensor not in TENSORS or not names or not set(names) <= set(PHASES):
        raise OffloadError(f"--offload item {text!r} is not tensor:phase[+phase...] with a tensor of "
                           f"{', '.join(TENSORS)} and phases of {', '.join(PHASES)}")
    if len(set(names)) != len(names):
        raise OffloadError(f"--offload item {text!r} names a phase twice")
    return Item(tensor, tuple(names))


def parse(text: str | None, rules: Rules, *, mode: str, chain: str | None = None, sampler_bands: str | None = None,
          template_output: str | None = None, prefetch: int | None = None) -> Offload:
    """The checked and sorted :class:`Offload` of the ``--offload`` value ``text`` (None means ``none``) and the
    settings of ``--chain``, ``--sampler-bands``, ``--template-output`` and ``--prefetch`` (None when not given), for a
    run in ``mode``, one of ``store``, ``recompute`` and ``auto``.

    Raises :class:`OffloadError`, whose message names the rule, for a list or a setting that ``rules`` cannot run.
    """
    if mode not in _MODE_IDS:
        raise OffloadError(f"the mode is one of {', '.join(_MODE_IDS)}, not {mode!r}")
    text = NONE if text is None else text
    # Rule 1: none stands alone, and no item is empty.
    parts = [part.strip() for part in text.split(",")]
    if not all(parts):
        raise OffloadError(f"--offload {text!r} holds an empty item: join the items with single commas")
    if NONE in parts and len(parts) > 1:
        raise OffloadError(f"--offload {text!r}: none keeps every tensor on the GPU, so it stands alone")
    items = [] if parts == [NONE] else [_item(part) for part in parts]   # rule 2
    # Rule 3: one item per tensor.
    tensors = [item.tensor for item in items]
    twice = sorted({tensor for tensor in tensors if tensors.count(tensor) > 1})
    if twice:
        raise OffloadError(f"--offload {text!r} holds two items of {', '.join(twice)}: one item per tensor")
    # Rule 4: sorted into one order, each item one of the model's.
    items = sorted(items, key=lambda item: TENSORS.index(item.tensor))
    for item in items:
        if item.text not in rules.items:
            raise OffloadError(f"--offload item {item.text} is not one that this model runs: its items are "
                               f"{', '.join(rules.items)}")
    texts = {item.text for item in items}
    # Rule 5: auto picks from memory tables, which cover only the auto items and no setting.
    if mode == "auto":
        others = sorted(texts - set(rules.auto_items))
        if others:
            raise OffloadError(f"--mode auto has no memory table for {', '.join(others)}; it takes "
                               f"{' or '.join(rules.auto_items) or 'no item'}; pass --mode store or --mode recompute")
        given = [flag for flag, value in (("--chain", chain), ("--sampler-bands", sampler_bands),
                                          ("--template-output", template_output), ("--prefetch", prefetch))
                 if value is not None]
        if given:
            raise OffloadError(f"--mode auto has no memory table for {', '.join(given)}; pass --mode store or "
                               "--mode recompute")
    # Rule 6: the store-only items.
    for item in sorted(texts & set(rules.store_only)):
        if mode != "store":
            raise OffloadError(f"--offload item {item} holds what only store mode keeps, so --mode {mode} refuses "
                               "it; pass --mode store")
    trunk = "trunk" in next((item.phases for item in items if item.tensor == "pair"), ())
    # Rule 7: the chain rides on the round trips of the pair in host memory in the trunk.
    if chain is not None:
        if chain not in CHAINS:
            raise OffloadError(f"--chain is one of {', '.join(CHAINS)}, not {chain!r}")
        if not trunk:
            raise OffloadError("--chain sets the chained round trips of the pair in host memory in the trunk; it "
                               "needs a pair item with the trunk")
    # Rule 8: the sampler's bands, one spelling per configuration.
    implied = sorted(texts & set(rules.implies_sampler_bands))
    if sampler_bands is not None:
        if not rules.sampler_bands:
            raise OffloadError("this model has no --sampler-bands")
        if sampler_bands not in SWITCHES:
            raise OffloadError(f"--sampler-bands is one of {', '.join(SWITCHES)}, not {sampler_bands!r}")
        if implied:
            raise OffloadError(f"--offload item {implied[0]} runs the sampler in bands already, so it takes no "
                               "--sampler-bands")
    # Rule 9: the template module's output product, with the pair in host memory in the trunk.
    if template_output is not None:
        if not rules.template_output:
            raise OffloadError("this model has no --template-output")
        if template_output not in TEMPLATE_OUTPUTS:
            raise OffloadError(f"--template-output is one of {', '.join(TEMPLATE_OUTPUTS)}, not {template_output!r}")
        if not trunk:
            raise OffloadError("--template-output sets the template module's output product with the pair in host "
                               "memory in the trunk; it needs a pair item with the trunk")
    # Rule 10: the bands that load ahead, of the band rings of the trunk.
    if prefetch is not None:
        if not rules.prefetch:
            raise OffloadError("this model has no --prefetch")
        if prefetch not in PREFETCH_DEPTHS:
            raise OffloadError(f"--prefetch is one of {', '.join(map(str, PREFETCH_DEPTHS))}, not {prefetch!r}")
        if prefetch != DEFAULT_PREFETCH and not trunk:
            raise OffloadError(f"--prefetch {prefetch} sets the band rings of the pair in host memory in the trunk; "
                               "it needs a pair item with the trunk")
    # Rule 11: the model's own needs.
    for item, needed, reason in rules.needs:
        if item in texts and not texts & set(needed):
            raise OffloadError(f"--offload item {item} needs {' or '.join(needed)} in the same list: {reason}")
    flag = sampler_bands == "on"
    offload = Offload(tuple(items), chain=(chain or "all") if trunk else None, sampler_bands=bool(implied) or flag,
                      template_output=(template_output or "bands") if trunk else None,
                      prefetch=DEFAULT_PREFETCH if prefetch is None else prefetch, sampler_bands_flag=flag)
    # Rule 12: the settings that the model's items need, read after the defaults apply, so no default stands for one.
    for item, setting, value, reason in rules.needs_settings:
        if item in texts and getattr(offload, setting) != value:
            raise OffloadError(f"--offload item {item} needs {_SETTING_FLAGS[setting]} {value}: {reason}")
    return offload


def add_arguments(parser: argparse.ArgumentParser, rules: Rules) -> None:
    """``--offload`` and ``--chain``, and the flags that ``rules`` has: ``--sampler-bands``, ``--template-output`` and
    ``--prefetch``. Each defaults to None, which :func:`parse` reads as the default, so a script can tell a given flag
    from an absent one."""
    parser.add_argument("--offload", default=None,
                        help="the tensors in host memory: a comma list of tensor:phases items of "
                        f"{', '.join(rules.items)}, or none, which keeps every tensor on the GPU (default: none)")
    parser.add_argument("--chain", choices=CHAINS, default=None,
                        help="with the pair in host memory in the trunk, whether the next operation reads each band "
                        "before it goes back: all chains the round trips, none turns them off (default: all)")
    if rules.sampler_bands:
        parser.add_argument("--sampler-bands", choices=SWITCHES, default=None,
                            help="on runs the sampler's pair conditioning and logits in bands with no tensor in host "
                            "memory; the pair items in pinned host memory run them so already (default: off)")
    if rules.template_output:
        parser.add_argument("--template-output", choices=TEMPLATE_OUTPUTS, default=None,
                            help="with the pair in host memory in the trunk, the template module's output product in "
                            "bands or whole (default: bands)")
    if rules.prefetch:
        parser.add_argument("--prefetch", type=int, choices=PREFETCH_DEPTHS, default=None,
                            help="with the pair in host memory in the trunk, the bands that each copy loads ahead of "
                            f"the band that computes, 0 for none (default: {DEFAULT_PREFETCH})")


def from_args(args: argparse.Namespace, rules: Rules, *, mode: str) -> Offload:
    """:func:`parse` of the flags of :func:`add_arguments` in parsed ``args``."""
    return parse(getattr(args, "offload", None), rules, mode=mode, chain=getattr(args, "chain", None),
                 sampler_bands=getattr(args, "sampler_bands", None),
                 template_output=getattr(args, "template_output", None), prefetch=getattr(args, "prefetch", None))


def run_id(prefix: str, mode: str, offload: Offload) -> str:
    """The configuration ID of a run: ``S``, ``S-recompute`` or ``S-auto``, after ``<prefix>-`` for a port, then the
    list with ``:``, ``+`` and ``,`` written as ``-``, then the settings that are not the default. An ID holds no
    ``:``, ``,`` or ``+``, so a folder or a job name can carry it."""
    if mode not in _MODE_IDS:
        raise OffloadError(f"the mode is one of {', '.join(_MODE_IDS)}, not {mode!r}")
    parts = [f"{prefix}-{_MODE_IDS[mode]}" if prefix else _MODE_IDS[mode]]
    if offload.items:
        parts.append("-offload-" + offload.text.replace(":", "-").replace("+", "-").replace(",", "-"))
    if offload.chain == "none":
        parts.append("-chainnone")
    if offload.sampler_bands_flag:
        parts.append("-samplerbands")
    if offload.template_output == "whole":
        parts.append("-templatewhole")
    if offload.prefetch != DEFAULT_PREFETCH:
        parts.append(f"-prefetch{offload.prefetch}")
    return "".join(parts)


def _phase_words(phases: tuple[str, ...]) -> str:
    if len(phases) == 1:
        return f"the {phases[0]} phase"
    return f"the {', '.join(phases[:-1])} and {phases[-1]} phases"


def reader_name(mode: str, offload: Offload, *, short: bool = False) -> str:
    """The words of a configuration, for example "store + pair in host memory in the diffusion and confidence phases".

    ``short=True`` gives the benchmark's legends: a list with an item reads "store + offload" or "recompute + offload".
    """
    if mode not in _MODE_IDS:
        raise OffloadError(f"the mode is one of {', '.join(_MODE_IDS)}, not {mode!r}")
    if short and offload.items:
        return f"{mode} + offload"
    words = [mode] + [f"{_TENSOR_WORDS[item.tensor]} in host memory in {_phase_words(item.phases)}"
                      for item in offload.items]
    if offload.chain == "none":
        words.append("no chained passes")
    if offload.sampler_bands_flag:
        words.append("sampler bands")
    if offload.template_output == "whole":
        words.append("template output whole")
    if offload.prefetch != DEFAULT_PREFETCH:
        words.append(f"prefetch {offload.prefetch}")
    return " + ".join(words)
