"""CPU tests of the offload list (``src/runtime/offload_list.py``): each of the twelve rules of :func:`parse` with a
legal and an illegal list, the one order of a sorted list, and the text, the driver flags, the run ID and the reader
names of each configuration of the rename's name table. The rules here are stand-ins: AF3's items with the MSA item, the
operand item, the template sum item, four needs and two needed settings, and a port's items. ``tests/core/models/test_offload_rules.py`` tests each model's own rules. The module
loads by path without torch, as ``benchmarks/run/streamfold_run.py`` loads its helpers before launching a driver.
"""

import argparse
import subprocess
import sys

import pytest

from src.runtime.legacy.offload_list import (
    Item,
    Offload,
    OffloadError,
    Rules,
    add_arguments,
    from_args,
    parse,
    reader_name,
    run_id,
)
from tests.conftest import REPO

PINNED = ("pair:diffusion+confidence", "pair:trunk+diffusion+confidence")
EVERY = "pair:trunk+diffusion+confidence"
OPERAND = "operand:trunk+confidence"
SUM = "template-sum:trunk"
# AF3's table with the MSA, operand and template sum items, so that the needs of rule 11 hold four entries and rule 12
# two, one for each setting
RULES = Rules(
    items=("pair:diffusion", *PINNED, "logits:diffusion", "msa:trunk", OPERAND, SUM),
    store_only=("logits:diffusion",), auto_items=("pair:diffusion",), implies_sampler_bands=PINNED,
    sampler_bands=True, template_output=True, prefetch=True,
    needs=(("logits:diffusion", PINNED, "the banded cache build makes the logits"),
           ("msa:trunk", (EVERY,), "the MSA block streams the pair"),
           (OPERAND, (EVERY,), "the pair streams carry the slabs"),
           (SUM, (EVERY,), "the streamed template module keeps the sum")),
    needs_settings=((OPERAND, "chain", "none", "a chained round trip builds the whole operand"),
                    (SUM, "template_output", "bands", "the whole product reads the whole sum")))
PORT = Rules(items=PINNED)


@pytest.mark.parametrize(("text", "settings", "want"), [
    # rule 1
    pytest.param("none", {}, "none", id="1-none"),
    pytest.param(None, {}, "none", id="1-absent"),
    # rule 2
    pytest.param("pair:diffusion", {}, "pair:diffusion", id="2-item"),
    # rule 3
    pytest.param("pair:diffusion+confidence,logits:diffusion", {}, "pair:diffusion+confidence,logits:diffusion",
                 id="3-two-tensors"),
    # rule 4: the phases and the items take one order
    pytest.param("pair:confidence+trunk+diffusion", {}, EVERY, id="4-phase-order"),
    pytest.param(f"msa:trunk,logits:diffusion,{EVERY}", {}, f"{EVERY},logits:diffusion,msa:trunk", id="4-item-order"),
    pytest.param(f"{OPERAND},msa:trunk,{EVERY}", {"chain": "none"}, f"{EVERY},msa:trunk,{OPERAND}",
                 id="4-operand-last"),
    # rule 5
    pytest.param("pair:diffusion", {"mode": "auto"}, "pair:diffusion", id="5-auto"),
    # rule 6
    pytest.param(f"{EVERY},logits:diffusion", {"chain": "none"}, f"{EVERY},logits:diffusion", id="6-store"),
    # rule 7
    pytest.param(EVERY, {"chain": "none"}, EVERY, id="7-chain"),
    # rule 8
    pytest.param("none", {"sampler_bands": "on", "mode": "recompute"}, "none", id="8-bands"),
    pytest.param("pair:diffusion", {"sampler_bands": "on"}, "pair:diffusion", id="8-bands-pageable"),
    # rule 9
    pytest.param(EVERY, {"template_output": "whole"}, EVERY, id="9-template"),
    # rule 10
    pytest.param(EVERY, {"prefetch": 0}, EVERY, id="10-prefetch"),
    pytest.param("none", {"prefetch": 1}, "none", id="10-default-anywhere"),
    # rule 11
    pytest.param("pair:diffusion+confidence,logits:diffusion", {}, "pair:diffusion+confidence,logits:diffusion",
                 id="11-logits"),
    pytest.param(f"{EVERY},msa:trunk", {}, f"{EVERY},msa:trunk", id="11-msa"),
    # rule 12
    pytest.param(f"{EVERY},{OPERAND}", {"chain": "none", "mode": "recompute"}, f"{EVERY},{OPERAND}", id="12-operand"),
    pytest.param(f"{SUM},{EVERY}", {}, f"{EVERY},{SUM}", id="12-sum-default"),   # the default bands stand for the flag
    pytest.param(f"{SUM},{OPERAND},{EVERY}", {"chain": "none", "template_output": "bands"}, f"{EVERY},{OPERAND},{SUM}",
                 id="12-both"),
])
def test_each_rule_takes_a_legal_list(text, settings, want):
    settings = dict(settings)
    offload = parse(text, RULES, mode=settings.pop("mode", "store"), **settings)
    assert offload.text == want


@pytest.mark.parametrize(("text", "settings", "match"), [
    pytest.param("none,pair:diffusion", {}, "stands alone", id="1-none-beside"),
    pytest.param("pair:diffusion,", {}, "empty item", id="1-empty"),
    pytest.param("grid:trunk", {}, "not tensor:phase", id="2-tensor"),
    pytest.param("pair:sampling", {}, "not tensor:phase", id="2-phase"),
    pytest.param("pair:trunk+trunk", {}, "a phase twice", id="2-twice"),
    pytest.param("pair:diffusion,pair:diffusion+confidence", {}, "one item per tensor", id="3"),
    pytest.param("pair:trunk", {}, "not one that this model runs", id="4"),
    pytest.param("pair:diffusion+confidence", {"mode": "auto"}, "--mode auto has no memory table", id="5-item"),
    pytest.param("none", {"mode": "auto", "prefetch": 1}, "--mode auto has no memory table for --prefetch",
                 id="5-setting"),
    pytest.param("pair:diffusion+confidence,logits:diffusion", {"mode": "recompute"}, "--mode recompute refuses",
                 id="6"),
    pytest.param("pair:diffusion+confidence", {"chain": "none"}, "--chain .* needs a pair item with the trunk",
                 id="7"),
    pytest.param("pair:diffusion+confidence", {"sampler_bands": "on"}, "takes no --sampler-bands", id="8-implied"),
    pytest.param(EVERY, {"sampler_bands": "off"}, "takes no --sampler-bands", id="8-implied-off"),
    pytest.param("pair:diffusion+confidence", {"template_output": "whole"}, "needs a pair item with the trunk",
                 id="9"),
    pytest.param("none", {"prefetch": 0}, "--prefetch 0 .* needs a pair item with the trunk", id="10"),
    pytest.param("logits:diffusion", {}, "needs pair:diffusion\\+confidence or", id="11-no-pair"),
    pytest.param("msa:trunk", {}, "needs pair:trunk\\+diffusion\\+confidence", id="11-msa"),
    pytest.param(f"{PINNED[0]},{OPERAND}", {}, "needs pair:trunk\\+diffusion\\+confidence", id="11-operand"),
    # rule 12: the default chain all stands for no --chain none
    pytest.param(f"{EVERY},{OPERAND}", {}, "needs --chain none: a chained round trip", id="12-default"),
    pytest.param(f"{EVERY},{OPERAND}", {"chain": "all"}, "needs --chain none", id="12-all"),
    pytest.param(f"{EVERY},{SUM}", {"template_output": "whole"}, "needs --template-output bands: the whole product",
                 id="12-sum-whole"),
    pytest.param(SUM, {}, "needs pair:trunk\\+diffusion\\+confidence", id="11-sum"),
])
def test_each_rule_refuses_an_illegal_list(text, settings, match):
    settings = dict(settings)
    with pytest.raises(OffloadError, match=match):
        parse(text, RULES, mode=settings.pop("mode", "store"), **settings)


def test_a_model_without_a_setting_refuses_its_flag():
    for setting, flag in (({"sampler_bands": "on"}, "--sampler-bands"), ({"template_output": "whole"},
                                                                         "--template-output"),
                          ({"prefetch": 0}, "--prefetch")):
        with pytest.raises(OffloadError, match=f"this model has no {flag}"):
            parse(EVERY, PORT, mode="store", **setting)
    with pytest.raises(OffloadError, match="not one that this model runs"):
        parse("pair:diffusion", PORT, mode="store")
    with pytest.raises(ValueError, match="not among their items"):
        Rules(items=("pair:diffusion",), store_only=("logits:diffusion",))
    with pytest.raises(ValueError, match="not among their items"):
        Rules(items=("pair:diffusion",), needs_settings=((OPERAND, "chain", "none", "why"),))
    with pytest.raises(ValueError, match="not prefetch"):
        Rules(items=(OPERAND,), needs_settings=((OPERAND, "prefetch", "0", "why"),))


def test_one_set_of_items_gives_one_offload():
    spellings = ["logits:diffusion,pair:confidence+diffusion", "pair:diffusion+confidence,logits:diffusion",
                 " pair:diffusion+confidence , logits:diffusion "]
    offloads = {parse(text, RULES, mode="store") for text in spellings}
    assert len(offloads) == 1
    offload = offloads.pop()
    assert offload.items == (Item("pair", ("diffusion", "confidence")), Item("logits", ("diffusion",)))
    assert offload.phases("pair") == ("diffusion", "confidence") and offload.phases("msa") == ()
    assert offload.has("logits:diffusion") and not offload.has("pair:diffusion")
    assert (offload.chain, offload.sampler_bands, offload.sampler_bands_flag, offload.template_output,
            offload.prefetch) == (None, True, False, None, 1)
    every = parse(EVERY, RULES, mode="recompute")
    assert (every.chain, every.template_output) == ("all", "bands")   # the defaults with the pair in the trunk
    assert parse(None, RULES, mode="store") == Offload()


AF3_STORE_EVERY = "store + pair in host memory in the trunk, diffusion and confidence phases"
# The configurations of the rename's name table: (prefix, mode, list, settings, rules) and (the canonical flags after
# --offload, the run ID, the reader name).
CONFIGURATIONS = [
    (("", "store", "none", {}, RULES), ([], "S", "store")),
    (("", "recompute", None, {}, RULES), ([], "S-recompute", "recompute")),
    (("", "auto", None, {}, RULES), ([], "S-auto", "auto")),
    (("", "store", "pair:diffusion", {}, RULES),
     ([], "S-offload-pair-diffusion", "store + pair in host memory in the diffusion phase")),
    (("", "recompute", "pair:diffusion", {}, RULES),
     ([], "S-recompute-offload-pair-diffusion", "recompute + pair in host memory in the diffusion phase")),
    (("", "store", "pair:diffusion+confidence", {}, RULES),
     ([], "S-offload-pair-diffusion-confidence",
      "store + pair in host memory in the diffusion and confidence phases")),
    (("", "store", EVERY, {}, RULES), ([], "S-offload-pair-trunk-diffusion-confidence", AF3_STORE_EVERY)),
    (("", "recompute", EVERY, {}, RULES),
     ([], "S-recompute-offload-pair-trunk-diffusion-confidence",
      "recompute + pair in host memory in the trunk, diffusion and confidence phases")),
    (("", "store", f"{EVERY},logits:diffusion", {}, RULES),
     ([], "S-offload-pair-trunk-diffusion-confidence-logits-diffusion",
      f"{AF3_STORE_EVERY} + logits in host memory in the diffusion phase")),
    (("", "store", f"{EVERY},logits:diffusion", {"chain": "none"}, RULES),
     (["--chain", "none"], "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-chainnone",
      f"{AF3_STORE_EVERY} + logits in host memory in the diffusion phase + no chained passes")),
    (("", "recompute", EVERY, {"prefetch": 0}, RULES),
     (["--prefetch", "0"], "S-recompute-offload-pair-trunk-diffusion-confidence-prefetch0",
      "recompute + pair in host memory in the trunk, diffusion and confidence phases + prefetch 0")),
    (("", "recompute", EVERY, {"prefetch": 2}, RULES),
     (["--prefetch", "2"], "S-recompute-offload-pair-trunk-diffusion-confidence-prefetch2",
      "recompute + pair in host memory in the trunk, diffusion and confidence phases + prefetch 2")),
    (("", "store", EVERY, {"template_output": "whole"}, RULES),
     (["--template-output", "whole"], "S-offload-pair-trunk-diffusion-confidence-templatewhole",
      f"{AF3_STORE_EVERY} + template output whole")),
    (("", "recompute", None, {"sampler_bands": "on"}, RULES),
     (["--sampler-bands", "on"], "S-recompute-samplerbands", "recompute + sampler bands")),
    (("", "store", f"{EVERY},logits:diffusion,msa:trunk", {"chain": "none"}, RULES),
     (["--chain", "none"], "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk-chainnone",
      f"{AF3_STORE_EVERY} + logits in host memory in the diffusion phase + MSA in host memory in the trunk phase "
      "+ no chained passes")),
    (("", "store", f"{OPERAND},{EVERY},logits:diffusion,msa:trunk", {"chain": "none"}, RULES),
     (["--chain", "none"],
      "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk-operand-trunk-confidence-chainnone",
      f"{AF3_STORE_EVERY} + logits in host memory in the diffusion phase + MSA in host memory in the trunk phase "
      "+ operand b in host memory in the trunk and confidence phases + no chained passes")),
    (("", "store", f"{SUM},{OPERAND},{EVERY},logits:diffusion,msa:trunk", {"chain": "none"}, RULES),
     (["--chain", "none"],
      "S-offload-pair-trunk-diffusion-confidence-logits-diffusion-msa-trunk-operand-trunk-confidence-template-sum-trunk"
      "-chainnone",
      f"{AF3_STORE_EVERY} + logits in host memory in the diffusion phase + MSA in host memory in the trunk phase "
      "+ operand b in host memory in the trunk and confidence phases + template sum in host memory in the trunk phase "
      "+ no chained passes")),
    (("", "recompute", f"{SUM},{EVERY}", {}, RULES),
     ([], "S-recompute-offload-pair-trunk-diffusion-confidence-template-sum-trunk",
      "recompute + pair in host memory in the trunk, diffusion and confidence phases + template sum in host memory in "
      "the trunk phase")),
    (("Boltz2", "store", "pair:diffusion+confidence", {}, PORT),
     ([], "Boltz2-S-offload-pair-diffusion-confidence",
      "store + pair in host memory in the diffusion and confidence phases")),
    (("OF3p2", "recompute", EVERY, {}, PORT),
     ([], "OF3p2-S-recompute-offload-pair-trunk-diffusion-confidence",
      "recompute + pair in host memory in the trunk, diffusion and confidence phases")),
    (("OpenDDE", "store", EVERY, {}, PORT), ([], "OpenDDE-S-offload-pair-trunk-diffusion-confidence", AF3_STORE_EVERY)),
]


@pytest.mark.parametrize(("configuration", "want"), CONFIGURATIONS, ids=[want[1] for _, want in CONFIGURATIONS])
def test_each_configuration_has_its_flags_id_and_names(configuration, want):
    prefix, mode, text, settings, rules = configuration
    settings_flags, want_id, want_name = want
    offload = parse(text, rules, mode=mode, **settings)
    assert offload.flags() == ["--offload", offload.text, *settings_flags]
    assert run_id(prefix, mode, offload) == want_id
    assert not {":", ",", "+"} & set(want_id)
    assert reader_name(mode, offload) == want_name
    assert reader_name(mode, offload, short=True) == (f"{mode} + offload" if offload.items else want_name)
    # the canonical flags parse back to the same offload
    parser = argparse.ArgumentParser()
    add_arguments(parser, rules)
    assert from_args(parser.parse_args(offload.flags()), rules, mode=mode) == offload


def test_the_flags_follow_the_rules_and_take_no_old_flag():
    parser = argparse.ArgumentParser()
    add_arguments(parser, RULES)
    args = parser.parse_args([])
    assert (args.offload, args.chain, args.sampler_bands, args.template_output, args.prefetch) == (None,) * 5
    for flag, value in (("--chain", "some"), ("--sampler-bands", "yes"), ("--template-output", "rows"),
                        ("--prefetch", "4")):
        with pytest.raises(SystemExit):
            parser.parse_args([flag, value])
    for old in ("--offload-whole", "--offload-diffusion", "--host-logits", "--offload-phases"):
        with pytest.raises(SystemExit):
            parser.parse_args([old])
    port = argparse.ArgumentParser()
    add_arguments(port, PORT)
    assert not {"sampler_bands", "template_output", "prefetch"} & set(vars(port.parse_args([])))
    assert from_args(port.parse_args(["--offload", EVERY, "--chain", "none"]), PORT, mode="store").chain == "none"


def test_the_module_loads_by_path_without_torch():
    code = ("import importlib.util, sys\n"
            f"spec = importlib.util.spec_from_file_location('offload_list', {str(REPO / 'src/runtime/legacy/offload_list.py')!r})\n"
            "module = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(module)\n"
            "assert module.run_id('', 'store', module.parse('pair:diffusion', module.Rules(('pair:diffusion',)), "
            "mode='store')) == 'S-offload-pair-diffusion'\n"
            "assert 'torch' not in sys.modules, 'torch'\n")
    done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
